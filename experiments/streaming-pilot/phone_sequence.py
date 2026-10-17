"""Own phone model with a separate sequence blank for real-mixture adaptation.

Dense output0 remains human silence. Sequence output0 is a separate learned
blank; sequence1:40 reuses the39sound scores. Frame CE anchors their dense
meaning while human author words supervise CTC without fabricated phone times.
"""
import math
import torch
from torch import nn
from phone_model import PhoneAcoustic
from model import STRIDE,lengths


class PhoneSequenceAcoustic(PhoneAcoustic):
    def __init__(self,seed=0):
        super().__init__(seed)
        torch.manual_seed(seed+202);self.sequence_blank=nn.Linear(256,1)

    def initialize_parent(self,parent,blank_prior):
        if not math.isfinite(blank_prior) or not 0<blank_prior<1:
            raise ValueError('Invalid training-derived CTC blank prior')
        result=self.load_state_dict(parent,strict=False)
        if result.missing_keys!=['sequence_blank.weight','sequence_blank.bias'] or result.unexpected_keys:
            raise ValueError('Expected exact own dense-phone parent with only new blank head')
        with torch.no_grad():
            self.sequence_blank.bias.copy_(math.log(blank_prior/(1-blank_prior))+torch.logsumexp(self.ctc.bias[1:],0))

    def forward_sequence_chunk(self,pcm,state=None):
        if pcm.ndim!=2 or not pcm.shape[-1]:raise ValueError('Expected nonempty mono PCM batch')
        sequence,tails=self.features.chunk(pcm,None if state is None else state['tails'])
        hidden=None if state is None else state['hidden']
        if sequence.shape[1]:
            sequence,hidden=self.recurrent(self.projection(sequence),hidden)
            dense=self.ctc(sequence);voice=self.voice(sequence).squeeze(-1)
            sequence_logits=torch.cat((self.sequence_blank(sequence),dense[...,1:]),dim=-1)
        else:
            dense=pcm.new_empty(pcm.shape[0],0,40);sequence_logits=dense.clone();voice=pcm.new_empty(pcm.shape[0],0)
        return dense,sequence_logits,voice,{'tails':tails,'hidden':hidden}

    def forward_chunk(self,pcm,state=None):
        dense,_,voice,state=self.forward_sequence_chunk(pcm,state)
        return dense,voice,state


def sequence_supervised_chunk(model,pcm,context=None):
    state=None;skip=0
    if context is not None and context.shape[-1]:
        count=context.shape[-1]
        if count%STRIDE:raise ValueError('Priming must preserve global spectral frame phase')
        with torch.no_grad():_,_,_,state=model.forward_sequence_chunk(context)
        skip=count//STRIDE-max(0,int(lengths(torch.tensor(count))))
    dense,sequence,voice,_=model.forward_sequence_chunk(pcm,state)
    return dense[:,skip:],sequence[:,skip:],voice[:,skip:]
