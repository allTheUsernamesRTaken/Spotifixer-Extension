"""Own scratch spectral CNN/GRU with40 directly supervised sung-phone classes.

Same trunk/state/frame clock as the character candidate; fresh learned weights.
During human frame-supervised training, output0 is annotated silence, NOT a CTC
blank. Any later sequence-loss adaptation must explicitly change that contract.
"""
import torch
from torch import nn
from mel_model import MelAcoustic
from incremental_model import IncrementalStream
from nus48e import CLASSES


class PhoneAcoustic(MelAcoustic):
    def __init__(self,seed=0):
        super().__init__(seed)
        torch.manual_seed(seed+101);self.ctc=nn.Linear(256,len(CLASSES))

    def forward_chunk(self,pcm,state=None):
        logits,voice,state=super().forward_chunk(pcm,state)
        if not logits.shape[1]:logits=pcm.new_empty(pcm.shape[0],0,len(CLASSES))
        return logits,voice,state


class PhoneStream(IncrementalStream):
    """Received dense phone posteriors; silence0 is not claimed CTC blank."""
    def __init__(self,model,device='cpu',right_context=0.):
        super().__init__(model,device,right_context)

    def reset(self):
        super().reset();self.pending=torch.empty(0,len(CLASSES))
