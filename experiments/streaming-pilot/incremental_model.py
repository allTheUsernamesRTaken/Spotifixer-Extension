"""Freshly initialized CNN/GRU with chunk-invariant, bounded streaming state.

PCM uses the capture's fixed [-1,1] scale; no recording/window statistics enter
inference. LayerNorm sees channels of one frame only. Valid convolutions retain
their unconsumed input tail, and the GRU retains hidden state until reset.
This changes normalization/history versus model.py and requires new training.
"""
import torch
import math
from torch import nn
from model import LABELS,PACKET,RECEPTIVE,SAMPLE_RATE,STRIDE,lengths

SPEC=((10,5),(3,2),(3,2),(3,2),(3,2),(2,2),(2,2))


class ConvBlock(nn.Module):
    def __init__(self,channels,kernel,stride):
        super().__init__()
        self.conv=nn.Conv1d(channels,512,kernel,stride,bias=False)
        self.norm=nn.LayerNorm(512)
        self.activation=nn.GELU()

    def chunk(self,values,tail=None):
        if tail is not None: values=torch.cat((tail,values),dim=-1)
        kernel,stride=self.conv.kernel_size[0],self.conv.stride[0]
        if values.shape[-1]<kernel:
            return values.new_empty(values.shape[0],512,0),values
        raw=self.conv(values)
        # clone avoids retaining the large chunk's backing storage in inference.
        remaining=values[...,raw.shape[-1]*stride:].clone()
        return self.activation(self.norm(raw.transpose(1,2))).transpose(1,2),remaining


def detach_state(state):
    """Explicit truncated-BPTT boundary; never silently detach training history."""
    if state is None:return None
    return {'tails':[value.detach() for value in state['tails']],
            'hidden':state['hidden'].detach() if state['hidden'] is not None else None}


def state_elements(state):
    if state is None:return 0
    return sum(value.numel() for value in state['tails'])+(state['hidden'].numel() if state['hidden'] is not None else 0)


class IncrementalAcoustic(nn.Module):
    def __init__(self,seed=0,initialization='scratch'):
        super().__init__();torch.manual_seed(seed)
        if initialization not in ('scratch','pretrained'):raise ValueError('Unknown initialization')
        self.features=nn.ModuleList(ConvBlock(1 if index==0 else 512,kernel,stride)
                                    for index,(kernel,stride) in enumerate(SPEC))
        if initialization=='pretrained':
            from model import Acoustic
            # Cached speech CNN kernels only. Both arms keep identical per-frame
            # normalization and new GRU/heads. No Transformer weights transfer.
            reference=Acoustic('pretrained',seed)
            copy_frontend_kernels(self.features,reference.features)
            del reference
        torch.manual_seed(seed+100)
        self.projection=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,256),nn.GELU())
        # No stochastic chunk-size-dependent dropout: train/eval use the same
        # recurrent computation. Weight decay remains available to the trainer.
        self.recurrent=nn.GRU(256,256,num_layers=3,batch_first=True,dropout=0.)
        self.ctc=nn.Linear(256,len(LABELS));self.voice=nn.Linear(256,1)

    def forward_chunk(self,pcm,state=None):
        if pcm.ndim!=2 or not pcm.shape[-1]:raise ValueError('Expected nonempty batch of mono PCM')
        values=pcm[:,None,:];tails=[]
        for index,block in enumerate(self.features):
            values,tail=block.chunk(values,None if state is None else state['tails'][index])
            tails.append(tail)
        hidden=None if state is None else state['hidden']
        if values.shape[-1]:
            sequence,hidden=self.recurrent(self.projection(values.transpose(1,2)),hidden)
            logits=self.ctc(sequence);voice=self.voice(sequence).squeeze(-1)
        else:
            logits=pcm.new_empty(pcm.shape[0],0,len(LABELS));voice=pcm.new_empty(pcm.shape[0],0)
        return logits,voice,{'tails':tails,'hidden':hidden}

    def forward(self,pcm):
        logits,voice,_=self.forward_chunk(pcm)
        return logits,voice


def copy_frontend_kernels(destination,source):
    kernels=[module.weight for module in source.modules() if isinstance(module,nn.Conv1d)]
    if len(kernels)!=len(destination) or any(a.shape!=b.conv.weight.shape for a,b in zip(kernels,destination)):
        raise ValueError('Cached frontend convolution architecture differs')
    with torch.no_grad():
        for weights,block in zip(kernels,destination):block.conv.weight.copy_(weights)


def initialize_blank_prior(model,prior):
    """Change only the learnable blank intercept, at zero hidden activation.

    This is an initialization heuristic, not a calibrated frame probability.
    Without it CTC can reduce early loss by saturating the recurrent encoder.
    """
    if not math.isfinite(prior) or not 0<prior<1:raise ValueError('Invalid blank initialization prior')
    with torch.no_grad():
        model.ctc.bias[0].copy_(math.log(prior/(1-prior))+torch.logsumexp(model.ctc.bias[1:],0))


def supervised_chunk(model,pcm,context=None):
    """Prime with preceding audio, then retain the crop's original frame grid.

Context must be globally stride-aligned. A bridging CNN frame can start before
the target crop; it updates the recurrent state but is excluded from crop loss.
Context priming is no-grad; callers own sequence/TBPTT scheduling.
"""
    state=None;skip=0
    if context is not None and context.shape[-1]:
        count=context.shape[-1]
        if count%STRIDE:raise ValueError('Priming context must preserve the global convolution phase')
        with torch.no_grad():_,_,state=model.forward_chunk(context)
        skip=count//STRIDE-max(0,int(lengths(torch.tensor(count))))
    logits,voice,_=model.forward_chunk(pcm,state)
    return logits[:,skip:],voice[:,skip:]


class IncrementalStream:
    def __init__(self,model,device='cpu',right_context=.24):
        if not 0<=right_context<=.48:raise ValueError('Unsupported context')
        self.model=model.eval();self.device=device;self.context_samples=round(right_context*SAMPLE_RATE)
        self.reset()

    def reset(self):
        self.state=None;self.received=self.generated=self.emitted=0
        self.pending=torch.empty(0,len(LABELS));self.pending_voice=torch.empty(0)

    @property
    def retained_elements(self):
        return state_elements(self.state)+self.pending.numel()+self.pending_voice.numel()

    def accept(self,packet):
        packet=torch.as_tensor(packet,dtype=torch.float32).cpu()
        if packet.ndim!=1 or not 0<len(packet)<=PACKET or not torch.isfinite(packet).all() or packet.abs().max()>1.001:
            raise ValueError('Expected finite normalized mono received PCM, 1–3840 samples')
        with torch.inference_mode():
            logits,voice,self.state=self.model.forward_chunk(packet[None].to(self.device),self.state)
            self.pending=torch.cat((self.pending,logits[0].log_softmax(-1).cpu()))
            self.pending_voice=torch.cat((self.pending_voice,voice[0].sigmoid().cpu()))
        self.received+=len(packet);self.generated+=logits.shape[1]
        ready=max(0,(self.received-RECEPTIVE-self.context_samples)//STRIDE+1)
        count=ready-self.emitted
        if not 0<=count<=len(self.pending):raise ValueError('Acoustic frame clock mismatch')
        times=(torch.arange(self.emitted,ready,dtype=torch.float64)*STRIDE+RECEPTIVE/2)/SAMPLE_RATE
        result=self.pending[:count],self.pending_voice[:count],times
        # Compact clones release the old pending buffers, just like conv tails.
        self.pending=self.pending[count:].clone();self.pending_voice=self.pending_voice[count:].clone()
        self.emitted=ready
        return result
