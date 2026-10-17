"""Own dense/CTC heads with independent sound projections, shared causal trunk.

CTC sounds copy the own scratch parent at initialization; they are then free to
learn sparse sequence emissions without changing the dense classifier directly.
Blank initialization and all input/state clocks match the shared-head baseline.
"""
import math
import torch
from torch import nn
from phone_sequence import PhoneSequenceAcoustic


class SeparatePhoneSequenceAcoustic(PhoneSequenceAcoustic):
    def __init__(self,seed=0):
        super().__init__(seed)
        # Initial values are replaced by own parent rows. Do not consume a new
        # RNG stream merely to allocate this independent projection.
        with torch.random.fork_rng(devices=[]):self.sequence_sounds=nn.Linear(256,39)

    def initialize_parent(self,parent,blank_prior):
        if not math.isfinite(blank_prior) or not 0<blank_prior<1:raise ValueError('Invalid original blank prior')
        loaded=self.load_state_dict(parent,strict=False)
        expected={'sequence_blank.weight','sequence_blank.bias','sequence_sounds.weight','sequence_sounds.bias'}
        if set(loaded.missing_keys)!=expected or loaded.unexpected_keys:raise ValueError('Expected exact own dense parent and separate new sequence projections')
        with torch.no_grad():
            self.sequence_sounds.weight.copy_(self.ctc.weight[1:]);self.sequence_sounds.bias.copy_(self.ctc.bias[1:])
            self.sequence_blank.bias.copy_(math.log(blank_prior/(1-blank_prior))+torch.logsumexp(self.ctc.bias[1:],0))

    def forward_sequence_chunk(self,pcm,state=None):
        if pcm.ndim!=2 or not pcm.shape[-1]:raise ValueError('Expected nonempty mono PCM batch')
        sequence,tails=self.features.chunk(pcm,None if state is None else state['tails'])
        hidden=None if state is None else state['hidden']
        if sequence.shape[1]:
            sequence,hidden=self.recurrent(self.projection(sequence),hidden)
            dense=self.ctc(sequence);voice=self.voice(sequence).squeeze(-1)
            logits=torch.cat((self.sequence_blank(sequence),self.sequence_sounds(sequence)),dim=-1)
        else:
            dense=pcm.new_empty(pcm.shape[0],0,40);logits=dense.clone();voice=pcm.new_empty(pcm.shape[0],0)
        return dense,logits,voice,{'tails':tails,'hidden':hidden}


class SeparatePhoneCtcAcoustic(SeparatePhoneSequenceAcoustic):
    def forward_chunk(self,pcm,state=None):
        _,sequence,voice,state=self.forward_sequence_chunk(pcm,state)
        return sequence,voice,state
