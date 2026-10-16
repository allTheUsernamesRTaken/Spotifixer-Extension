"""Bounded received16kPCM SOFA worker; no recording paths or future inputs."""
import json
from math import ceil,floor
from time import perf_counter,time
import sys
import numpy as np
from scipy.signal import resample_poly
import torch
from torch import nn
from prepare_muljam import HERE,sha256
from fetch_sofa import EXPECTED,SIZE


class SofaStream:
    def __init__(self,deadline,device='cuda',lookahead=.24):
        if device not in ('cpu','cuda') or lookahead not in (0.,.24): raise ValueError('Frozen device/context choices required')
        self.deadline=deadline; self.device=device; self.lookahead=lookahead
        if time()>=deadline: raise TimeoutError('SOFA deadline')
        started=perf_counter(); torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        torch.set_float32_matmul_precision('highest')
        inventory=HERE/'results/sofa-inventory-v1'; source=inventory/'source'
        pinned=json.loads((inventory/'receipt.json').read_text())
        asset=HERE/'results/sofa-assets-v1/combined.ckpt'
        if asset.stat().st_size!=SIZE or sha256(asset)!=EXPECTED: raise ValueError('Exact pinned singing checkpoint required')
        for name,checksum in pinned['source_files_sha256'].items():
            if sha256(source/name)!=checksum: raise ValueError('Pinned source changed')
        if torch.serialization.get_unsafe_globals_in_checkpoint(asset): raise ValueError('No unsafe checkpoint globals permitted')
        checkpoint=torch.load(asset,map_location='cpu',weights_only=True,mmap=True)
        params=checkpoint['hyper_parameters']; self.config=params['melspec_config']
        config=params['model_config']; sys.path.insert(0,str(source))
        from modules.layer.backbone.unet import UNetBackbone
        from modules.layer.block.resnet_block import ResidualBasicBlock
        from modules.layer.scaling.stride_conv import DownSampling,UpSampling
        from modules.rmvpe.spec import MelSpectrogram
        class Inference(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone=UNetBackbone(128,config['hidden_dims'],config['hidden_dims'],ResidualBasicBlock,
                    DownSampling,UpSampling,down_sampling_factor=config['down_sampling_factor'],
                    down_sampling_times=config['down_sampling_times'],channels_scaleup_factor=config['channels_scaleup_factor'])
                self.head=nn.Linear(config['hidden_dims'],42)
            def forward(self,values):
                logits=self.head(self.backbone(values))
                return torch.cat([logits[:,:,[1]],logits[:,:,3:]],dim=-1)
        self.model=Inference().eval()
        self.model.load_state_dict({k:v for k,v in checkpoint['state_dict'].items() if k.startswith(('backbone.','head.'))},strict=True)
        self.model.to(device)
        mel=self.config
        if (mel['sample_rate'],mel['hop_length'],mel['scale_factor'],mel['n_mels'])!=(44100,512,4,128):
            raise ValueError('Unexpected pinned acoustic time grid')
        self.extractor=MelSpectrogram(mel['n_mels'],mel['sample_rate'],mel['win_length'],mel['hop_length'],
            mel['n_fft'],mel['fmin'],mel['fmax'],mel['clamp']).to(device)
        self.pcm=np.empty(0,dtype=np.float32); self.origin=0; self.samples=0; self.emitted=0
        self.load_seconds=perf_counter()-started; self.last_window=None
        self.model_sha256=EXPECTED; self.code_revision=pinned['code_revision']

    def synchronize(self):
        if self.device=='cuda': torch.cuda.synchronize()

    @torch.inference_mode()
    def window_logits(self,native_pcm):
        waveform=torch.from_numpy(native_pcm).to(self.device)[None]
        features=self.extractor(waveform)
        std=features.std()
        if not torch.isfinite(std): raise ValueError('Invalid received mel normalization')
        if std<=1e-8:
            # No spectral evidence survives the pinned mel floor. Normalizing
            # this constant window would divide by zero; abstain explicitly.
            blank=torch.full((features.shape[-1]*4,40),-40.,device=self.device)
            blank[:,0]=0.
            return blank.log_softmax(-1)
        features=(features-features.mean())/std
        features=features.repeat_interleave(4,dim=-1).transpose(1,2)
        output=self.model(features).log_softmax(-1)[0]
        return output

    def push(self,pcm):
        started=perf_counter()
        values=np.asarray(pcm,dtype=np.float32)
        if values.ndim!=1 or not 0<len(values)<=16000 or not np.isfinite(values).all() or np.max(np.abs(values))>1.001:
            raise ValueError('Finite normalized received16kmono packet required')
        if time()>=self.deadline: raise TimeoutError('SOFA stream deadline')
        self.pcm=np.r_[self.pcm,values]; self.samples+=len(values)
        endpoint=self.samples/16000
        # Global mel origin is a multiple512native samples; resampling origin
        # is a multiple160input samples (441native), retaining exact phase.
        native_end=self.samples*44100//16000
        native_start=max(0,((native_end-6*44100)//512)*512)
        input_start=(native_start*160//441)//160*160
        if input_start<self.origin: raise ValueError('Bounded history lost required phase context')
        native=resample_poly(self.pcm[input_start-self.origin:],441,160).astype(np.float32)
        native=native[native_start-input_start*441//160:]
        expected=native_end-native_start
        if len(native)<expected: raise ValueError('Received resampler clock truncated')
        native=native[:expected]
        origin_frame=native_start//128
        if self.emitted<origin_frame: raise ValueError('Unemitted frame gap in bounded window')
        ready=max(0,floor((self.samples/16000-self.lookahead)*44100/128+1e-8))
        first=self.emitted
        if ready<first: raise ValueError('Acoustic readiness moved backwards')
        self.synchronize(); tick=perf_counter()
        logits=self.window_logits(native)
        self.synchronize(); inference=perf_counter()-tick
        left,right=first-origin_frame,ready-origin_frame
        if not 0<=left<=right<=len(logits): raise ValueError('Ready frame grid outside actual received window')
        self.window_cache=logits.cpu().numpy().copy()
        selected=self.window_cache[left:right].copy()
        self.emitted=ready
        self.last_window={'native_pcm':native,'origin_frame':origin_frame,'left':left,'right':right,'selected':selected}
        # Enough for next6second window plus resampling support/phase rounding.
        keep=max(0,((self.samples-7*16000)//160)*160)
        if keep>self.origin:
            self.pcm=self.pcm[keep-self.origin:]; self.origin=keep
        if len(self.pcm)>8*16000: raise ValueError('Received history cap exceeded')
        return selected,{'first_frame':first,'frames':len(selected),'prefix_end':endpoint,'frame_seconds':128/44100,
            'window_start':native_start/44100,'lookahead_seconds':self.lookahead,'inference_seconds':inference,
            'latest_feature_age':endpoint-(ready-1)*128/44100 if ready else None,
            'measured_service_seconds':perf_counter()-started,'retained_pcm_samples':len(self.pcm)}
