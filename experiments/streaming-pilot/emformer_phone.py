"""Comparable dense-phone scratch/pretrained full streaming-encoder candidate.

Both arms share cached official speech feature-normalization constants and the
same architecture. Scratch loads no learned encoder weights. Learned40-class
phone/activity heads start fresh in both. Not the2M CNN/GRU architecture control.
"""
import torch
from torch import nn
from emformer_model import EmformerAcoustic,EmformerStream,RIGHT,SEGMENT
from nus48e import CLASSES


class EmformerPhoneAcoustic(EmformerAcoustic):
    def __init__(self,asset_directory=None,seed=0,initialization='pretrained'):
        super().__init__(asset_directory,seed,initialization)
        torch.manual_seed(seed+101);self.ctc=nn.Linear(1024,len(CLASSES))

    def forward(self,pcm):
        if pcm.ndim!=2 or pcm.shape[-1]<201:raise ValueError('Expected mono received PCM batch')
        features=self.features(pcm);main=max(0,(features.shape[1]-RIGHT)//SEGMENT)*SEGMENT
        if not main:return pcm.new_empty(pcm.shape[0],0,len(CLASSES)),pcm.new_empty(pcm.shape[0],0)
        values,_=self.encoder(features[:,:main+RIGHT],torch.full((pcm.shape[0],),main+RIGHT,dtype=torch.int64,device=pcm.device))
        return self.ctc(values),self.voice(values).squeeze(-1)


class EmformerPhoneStream(EmformerStream):
    def accept(self,packet):
        log_probs,voice,times=super().accept(packet)
        if not len(times):log_probs=torch.empty(0,len(CLASSES))
        return log_probs,voice,times
