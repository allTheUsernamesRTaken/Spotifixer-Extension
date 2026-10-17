"""Tie dense phone occupancy to the declared original-studio activity proxy.

No phone identities/timestamps are invented. On known weak activity frames,
the summed39sound posterior must agree with singing versus no singing. This
prevents a separate activity head hiding dense all-silence collapse. The source
proxy can include breaths/bleed and miss quiet singing; it is not human phone gold.
"""
import torch


def dense_activity_loss(logits,voice,known,class_weights):
    if logits.ndim!=2 or logits.shape[1]!=40 or voice.shape!=logits.shape[:1] or known.shape!=voice.shape or known.dtype!=torch.bool:
        raise ValueError('Expected dense scores and aligned weak activity mask')
    weights=torch.as_tensor(class_weights,device=logits.device,dtype=logits.dtype)
    if weights.shape!=(40,) or not torch.isfinite(weights).all() or (weights<=0).any():raise ValueError('Invalid CE weights')
    if not known.any():return logits.sum()*0
    if not torch.isfinite(voice).all() or ((voice<0)|(voice>1)).any():raise ValueError('Invalid weak voicing target')
    corrected=logits-weights.log()
    log_odds=torch.logsumexp(corrected[:,1:],dim=-1)-corrected[:,0]
    return torch.nn.functional.binary_cross_entropy_with_logits(log_odds[known],voice[known])
