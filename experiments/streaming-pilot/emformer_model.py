"""Secondary pretrained streaming-encoder candidate, with fresh CTC/voice heads.

Official speech Emformer encoder, not an acoustic teacher or scratch model.
Exact global centered STFT frames wait for real right-hand samples; no chunk-end
reflection/future padding at inference. Model blocks use160ms main+40ms context.
"""
import json
from pathlib import Path
import torch
from torch import nn
from data import HERE,sha256
from model import LABELS,SAMPLE_RATE,PACKET

HOP=160
SEGMENT=16
RIGHT=4
REDUCTION=4


class SpeechFeatures(nn.Module):
    def __init__(self,statistics):
        super().__init__()
        import torchaudio
        self.register_buffer('window',torch.hann_window(400))
        self.register_buffer('mel_bank',torchaudio.functional.melscale_fbanks(201,0,8000,80,16000))
        self.register_buffer('mean',torch.tensor(statistics['mean']))
        self.register_buffer('invstddev',torch.tensor(statistics['invstddev']))

    def chunk(self,pcm,tail=None,started=False):
        values=pcm if tail is None else torch.cat((tail,pcm),dim=-1)
        if not started:
            if values.shape[-1]<=200:return pcm.new_empty(pcm.shape[0],0,80),values.clone(),False
            values=torch.nn.functional.pad(values[:,None],(200,0),mode='reflect')[:,0]
            started=True
        count=max(0,(values.shape[-1]-400)//HOP+1)
        if count:
            frames=values.unfold(-1,400,HOP)
            power=torch.fft.rfft(frames*self.window).abs().square()
            energy=(power@self.mel_bank)*(32767.**2)
            # Official bundle's piecewise-linear log, expressed without in-place
            # modification so this same frontend can train with gradients.
            features=torch.where(energy>torch.e,energy.clamp_min(torch.e).log(),energy/torch.e)
            features=(features-self.mean)*self.invstddev
        else:features=pcm.new_empty(pcm.shape[0],0,80)
        return features,values[...,count*HOP:].clone(),started

    def forward(self,pcm):return self.chunk(pcm)[0]


class EmformerAcoustic(nn.Module):
    def __init__(self,asset_directory=None,seed=0,initialization='pretrained'):
        super().__init__()
        if initialization not in ('pretrained','scratch'):raise ValueError('Unknown initialization')
        directory=Path(asset_directory) if asset_directory is not None else HERE/'.models/emformer-v1'
        receipt=json.loads((directory/'receipt.json').read_text())
        if receipt.get('status')!='complete':raise ValueError('Expected verified prepared assets')
        for row in receipt['assets']:
            if sha256(directory/row['file'])!=row['sha256']:raise ValueError('Asset checksum mismatch')
        import torchaudio
        torch.manual_seed(seed)
        base=torchaudio.models.emformer_rnnt_base(num_symbols=4097)
        self.encoder=base.transcriber
        del base
        if initialization=='pretrained':
            state=torch.load(directory/'emformer_rnnt_base_librispeech.pt',map_location='cpu',weights_only=True)
            self.encoder.load_state_dict({name.removeprefix('transcriber.'):value for name,value in state.items() if name.startswith('transcriber.')})
        # Identical deterministic computation in train/eval. This is a declared
        # fine-tuning choice, not a claim that original ASR training used no dropout.
        for module in self.encoder.modules():
            if isinstance(module,nn.Dropout):module.p=0.
            if hasattr(module,'dropout') and isinstance(module.dropout,(int,float)):module.dropout=0.
        self.features=SpeechFeatures(json.loads((directory/'global_stats_rnnt_librispeech.json').read_text()))
        torch.manual_seed(seed+100)
        self.ctc=nn.Linear(1024,len(LABELS));self.voice=nn.Linear(1024,1)

    def forward(self,pcm):
        if pcm.ndim!=2 or pcm.shape[-1]<201:raise ValueError('Expected mono received PCM batch')
        features=self.features(pcm)
        main=max(0,(features.shape[1]-RIGHT)//SEGMENT)*SEGMENT
        if not main:return pcm.new_empty(pcm.shape[0],0,len(LABELS)),pcm.new_empty(pcm.shape[0],0)
        values,_=self.encoder(features[:,:main+RIGHT],torch.full((pcm.shape[0],),main+RIGHT,dtype=torch.int64,device=pcm.device))
        return self.ctc(values),self.voice(values).squeeze(-1)

    def encode_block(self,features,state=None):
        if features.ndim!=3 or features.shape[1:]!=(SEGMENT+RIGHT,80):
            raise ValueError('Expected20 spectral frames per block')
        values,_,state=self.encoder.infer(features,torch.full((features.shape[0],),SEGMENT+RIGHT,dtype=torch.int64,device=features.device),state)
        return self.ctc(values),self.voice(values).squeeze(-1),state


class EmformerStream:
    """Packetization-independent global feature frames and cached encoder state.

    No final padding: residual audio/features remain un-emitted until more real
    audio arrives. The scoring denominator must retain that trailing abstention.
    """
    def __init__(self,model,device='cpu'):
        self.model=model.eval();self.device=device;self.reset()

    def reset(self):
        self.raw=None;self.started=False;self.features=torch.empty(1,0,80,device=self.device)
        self.state=None;self.received=self.emitted=0

    @property
    def retained_elements(self):
        cached=sum(t.numel() for layer in self.state for t in layer) if self.state is not None else 0
        return cached+self.features.numel()+(self.raw.numel() if self.raw is not None else 0)

    def accept(self,packet):
        pcm=torch.as_tensor(packet,dtype=torch.float32)
        if pcm.ndim!=1 or not 0<len(pcm)<=PACKET or not torch.isfinite(pcm).all() or pcm.abs().max()>1.001:
            raise ValueError('Expected finite normalized mono PCM of1–3840samples')
        with torch.inference_mode():
            features,self.raw,self.started=self.model.features.chunk(pcm[None].to(self.device),self.raw,self.started)
            self.features=torch.cat((self.features,features),dim=1)
            logits=[];voice=[];times=[]
            while self.features.shape[1]>=SEGMENT+RIGHT:
                values,activity,self.state=self.model.encode_block(self.features[:,:SEGMENT+RIGHT],self.state)
                self.features=self.features[:,SEGMENT:].clone()
                logits.append(values[0].log_softmax(-1).cpu());voice.append(activity[0].sigmoid().cpu())
                # Each encoder frame reduces four10ms-centered input frames.
                times.append((torch.arange(SEGMENT//REDUCTION,dtype=torch.float64)+self.emitted)*.04+.015)
                self.emitted+=SEGMENT//REDUCTION
        self.received+=len(pcm)
        if not logits:return torch.empty(0,len(LABELS)),torch.empty(0),torch.empty(0,dtype=torch.float64)
        return torch.cat(logits),torch.cat(voice),torch.cat(times)
