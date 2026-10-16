"""All SOFA heads on bounded received windows, optionally isolated vocals.

Retains the pinned original model and preprocessing. Old received emissions are
never revised. This module takes packets, never recording paths or annotations.
"""
from time import perf_counter
import numpy as np
import torch
from prepare_muljam import HERE,sha256
from sofa_stream import SofaStream

CLASSES=['BACKGROUND','AA','AE','AH','AO','AW','AY','B','CH','D','DH','EH','ER','EY',
         'F','G','HH','IH','IY','JH','K','L','M','N','NG','OW','OY','P','R','S','SH',
         'T','TH','UH','UW','V','W','Y','Z','ZH']


class SofaHeads(SofaStream):
    def __init__(self,deadline,vocals=False):
        started=perf_counter()
        super().__init__(deadline,lookahead=.24)
        self.separator=None; self.separation=None
        if vocals:
            from demucs.pretrained import get_model
            from demucs.apply import apply_model
            checkpoint=HERE.parent/'lyrics-alignment/.models/torchhub/checkpoints/955717e8-8726e21a.th'
            if not checkpoint.is_file(): raise FileNotFoundError('Existing separator required; no downloads')
            torch.hub.set_dir(str(checkpoint.parents[1])); torch.manual_seed(0)
            self.separator=get_model('htdemucs').cuda().eval()
            self.apply_separator=apply_model
            self.vocal_index=self.separator.sources.index('vocals')
            self.separation={'model':'htdemucs','checkpoint_sha256':sha256(checkpoint),
                'context':'received acoustic window only','window_seconds':6,'shifts':0,'split':False}
        self.load_seconds=perf_counter()-started

    @torch.inference_mode()
    def window_logits(self,native_pcm):
        waveform=torch.from_numpy(native_pcm).to(self.device)[None]
        if self.separator is not None:
            stereo=waveform.repeat(2,1)
            mean,scale=stereo.mean(),stereo.std().clamp_min(1e-6)
            estimates=self.apply_separator(self.separator,((stereo-mean)/scale)[None],device=self.device,
                shifts=0,split=False,progress=False,num_workers=0)[0]
            waveform=(estimates[self.vocal_index]*scale+mean).mean(0)[None]
            if waveform.shape[-1]!=len(native_pcm): raise ValueError('Separator changed received native grid')
        features=self.extractor(waveform); std=features.std()
        if not torch.isfinite(std): raise ValueError('Nonfinite SOFA mel normalization')
        if std<=1e-8:
            rows=features.shape[-1]*4
            frame=torch.full((rows,40),-40.,device=self.device); frame[:,0]=0.
            edge=torch.zeros(rows,device=self.device)
            ctc=frame.log_softmax(-1)
        else:
            features=((features-features.mean())/std).repeat_interleave(4,dim=-1).transpose(1,2)
            raw=self.model.head(self.model.backbone(features))[0]
            frame=raw[:,2:].log_softmax(-1)
            edge=((raw[:,0].sigmoid()-.1)/.8).clamp(0.,1.)
            ctc=torch.cat([raw[:,[1]],raw[:,3:]],dim=-1).log_softmax(-1)
        self.frame_cache=frame.cpu().numpy().copy()
        self.edge_cache=edge.cpu().numpy().copy()
        # For an independent same-window original-head check, not saved to disk.
        self.analysis_waveform=waveform
        return ctc

    def push(self,pcm):
        started=perf_counter()
        ctc,header=super().push(pcm)
        left,right=self.last_window['left'],self.last_window['right']
        frame=self.frame_cache[left:right].copy(); edge=self.edge_cache[left:right].copy()
        if len(ctc)!=len(frame) or len(edge)!=len(frame): raise ValueError('Head frame grids differ')
        header['measured_service_seconds']=perf_counter()-started
        return {'ctc':ctc,'frame':frame,'edge':edge},header
