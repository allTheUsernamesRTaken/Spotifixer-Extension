"""Scratch spectral CNN/GRU candidate with exact incremental state.

Fixed Hann/rFFT/triangular mel filters are signal processing, not learned or
pretrained features. Residual causal convolutions preserve spectral variation.
Same25ms receptive/20ms frame grid and CTC interface as the raw-wave baseline.
"""
import math
import torch
from torch import nn
from model import LABELS,STRIDE,RECEPTIVE,lengths


class CausalResidual(nn.Module):
    def __init__(self,dilation):
        super().__init__();self.context=2*dilation
        self.norm=nn.LayerNorm(256)
        self.conv=nn.Conv1d(256,256,3,dilation=dilation)

    def chunk(self,values,tail=None):
        if tail is None:tail=values.new_zeros(values.shape[0],256,self.context)
        normalized=self.norm(values.transpose(1,2)).transpose(1,2)
        joined=torch.cat((tail,normalized),dim=-1)
        remaining=joined[...,-self.context:].clone()
        if not values.shape[-1]:return values,remaining
        return values+torch.nn.functional.gelu(self.conv(joined))*.5,remaining


class MelFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('window',torch.hann_window(RECEPTIVE))
        edges=700*(10**torch.linspace(0,math.log10(1+8000/700),82)-1)
        frequencies=torch.linspace(0,8000,257)[:,None]
        rising=(frequencies-edges[:-2])/(edges[1:-1]-edges[:-2])
        falling=(edges[2:]-frequencies)/(edges[2:]-edges[1:-1])
        bank=torch.minimum(rising,falling).clamp_min(0)
        bank=bank*2/(edges[2:]-edges[:-2])
        if not torch.all(bank.sum(0)>0):raise ValueError('Empty mel filter')
        self.register_buffer('mel_bank',bank)
        self.input=nn.Linear(81,256)
        self.blocks=nn.ModuleList(CausalResidual(dilation) for dilation in (1,2,4,8))

    def spectral(self,frames):
        power=torch.fft.rfft(frames*self.window,n=512).abs().square()/self.window.square().sum()
        mel=(power@self.mel_bank).clamp_min(1e-10).log()
        energy=frames.square().mean(-1,keepdim=True).clamp_min(1e-10).log()
        # Fixed scales only; never window/recording statistics. Preserve an
        # explicit energy channel rather than treating CTC blank as silence.
        return torch.cat(((mel+10)/5,(energy+10)/5),dim=-1)

    def chunk(self,pcm,tails=None):
        values=pcm if tails is None else torch.cat((tails[0],pcm),dim=-1)
        count=max(0,(values.shape[-1]-RECEPTIVE)//STRIDE+1)
        if count:
            frames=values.unfold(-1,RECEPTIVE,STRIDE)
            sequence=torch.nn.functional.gelu(self.input(self.spectral(frames))).transpose(1,2)
        else:sequence=pcm.new_empty(pcm.shape[0],256,0)
        next_tails=[values[...,count*STRIDE:].clone()]
        for index,block in enumerate(self.blocks):
            sequence,tail=block.chunk(sequence,None if tails is None else tails[index+1]);next_tails.append(tail)
        return sequence.transpose(1,2),next_tails


class MelAcoustic(nn.Module):
    def __init__(self,seed=0):
        super().__init__();torch.manual_seed(seed)
        self.features=MelFeatures()
        torch.manual_seed(seed+100)
        self.projection=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,256),nn.GELU())
        self.recurrent=nn.GRU(256,256,num_layers=3,batch_first=True,dropout=0.)
        self.ctc=nn.Linear(256,len(LABELS));self.voice=nn.Linear(256,1)

    def forward_chunk(self,pcm,state=None):
        if pcm.ndim!=2 or not pcm.shape[-1]:raise ValueError('Expected nonempty mono PCM batch')
        sequence,tails=self.features.chunk(pcm,None if state is None else state['tails'])
        hidden=None if state is None else state['hidden']
        if sequence.shape[1]:
            sequence,hidden=self.recurrent(self.projection(sequence),hidden)
            logits,voice=self.ctc(sequence),self.voice(sequence).squeeze(-1)
        else:logits=pcm.new_empty(pcm.shape[0],0,len(LABELS));voice=pcm.new_empty(pcm.shape[0],0)
        return logits,voice,{'tails':tails,'hidden':hidden}

    def forward(self,pcm):
        logits,voice,_=self.forward_chunk(pcm);return logits,voice
