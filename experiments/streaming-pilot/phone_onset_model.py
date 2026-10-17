"""Own causal phone features plus a directly supervised phone-onset head.

Dense0 stays annotated silence. Event0 means no new phone onset, not silence
and not CTC's repeat-collapsing blank. All original learned weights come from
the own scratch lineage; only the onset projection is newly initialized.
"""
import math
import torch
from torch import nn
from phone_model import PhoneAcoustic
from model import STRIDE,lengths
from incremental_model import IncrementalStream


class PhoneOnsetAcoustic(PhoneAcoustic):
    def __init__(self,seed=0):
        super().__init__(seed);torch.manual_seed(seed+303);self.onset=nn.Linear(512,1)
        # Weighted BCE's initial raw log odds are zero at the train class prior.
        with torch.no_grad():self.onset.bias.zero_()

    def initialize_parent(self,parent):
        loaded=self.load_state_dict(parent,strict=False)
        if loaded.missing_keys!=['onset.weight','onset.bias'] or loaded.unexpected_keys:
            raise ValueError('Require exact own dense parent with only new onset head')

    def forward_onset_chunk(self,pcm,state=None):
        if pcm.ndim!=2 or not pcm.shape[-1]:raise ValueError('Expected nonempty mono PCM batch')
        features,tails=self.features.chunk(pcm,None if state is None else state['tails'])
        hidden=None if state is None else state['hidden']
        if features.shape[1]:
            previous=pcm.new_zeros((pcm.shape[0],256)) if hidden is None else hidden[-1]
            sequence,hidden=self.recurrent(self.projection(features),hidden)
            difference=sequence-torch.cat((previous[:,None],sequence[:,:-1]),dim=1)
            onset=self.onset(torch.cat((sequence,difference),dim=-1)).squeeze(-1)
            dense=self.ctc(sequence);voice=self.voice(sequence).squeeze(-1)
        else:
            dense=pcm.new_empty(pcm.shape[0],0,40);onset=pcm.new_empty(pcm.shape[0],0);voice=onset.clone()
        return dense,onset,voice,{'tails':tails,'hidden':hidden}

    def forward_chunk(self,pcm,state=None):
        dense,_,voice,state=self.forward_onset_chunk(pcm,state)
        return dense,voice,state


def supervised_onsets(model,pcm,prefix=None):
    state=None;skip=0
    if prefix is not None and prefix.shape[-1]:
        count=prefix.shape[-1]
        if count%STRIDE:raise ValueError('Priming must preserve original spectral phase')
        with torch.no_grad():_,_,_,state=model.forward_onset_chunk(prefix)
        skip=count//STRIDE-max(0,int(lengths(torch.tensor(count))))
    dense,onset,voice,_=model.forward_onset_chunk(pcm,state)
    return dense[:,skip:],onset[:,skip:],voice[:,skip:]


def event_log_probs(dense,onset,class_weights,positive_weight):
    if dense.shape[:-1]!=onset.shape or dense.shape[-1]!=40:raise ValueError('Changed phone-onset grid')
    if not math.isfinite(positive_weight) or positive_weight<=0:raise ValueError('Invalid training event weight')
    weights=torch.as_tensor(class_weights,device=dense.device,dtype=dense.dtype)
    if weights.shape!=(40,) or not torch.isfinite(weights).all() or (weights<=0).any():raise ValueError('Invalid dense CE weights')
    adjusted=onset-math.log(positive_weight)
    sounds=(dense[...,1:]-weights[1:].log()).log_softmax(-1)
    return torch.cat((torch.nn.functional.logsigmoid(-adjusted)[...,None],
        torch.nn.functional.logsigmoid(adjusted)[...,None]+sounds),dim=-1)


class PhoneOnsetEventAcoustic(PhoneOnsetAcoustic):
    def __init__(self,class_weights,positive_weight,seed=0):
        super().__init__(seed);self.positive_weight=float(positive_weight)
        self.register_buffer('event_class_weights',torch.tensor(class_weights,dtype=torch.float32),persistent=False)

    def forward_chunk(self,pcm,state=None):
        dense,onset,voice,state=self.forward_onset_chunk(pcm,state)
        return event_log_probs(dense,onset,self.event_class_weights,self.positive_weight),voice,state


class PhoneOnsetEventStream(IncrementalStream):
    def __init__(self,model,device='cpu'):super().__init__(model,device,right_context=0.)
    def reset(self):
        super().reset();self.pending=torch.empty(0,40)
