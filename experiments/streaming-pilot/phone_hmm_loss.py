"""Differentiable dense-phone path loss from human words, no invented timings.

Use the existing runtime topology and training-only dwell probabilities. Sum
over every complete phone/silence path in an author section. This uses the dense
silence score, not a CTC blank; it does not train sparse phone peaks. Canonical
phone identity comes from supplied human words; latent paths are not gold labels.
"""
import torch
from phone_alignment import PhoneGraph


@torch.jit.script
def safe_logsumexp(values:torch.Tensor):
    # An unreachable state has all -inf predecessors. Avoid undefined NaN
    # derivatives of logsumexp(-inf,-inf) without adding fake finite paths.
    reachable=torch.isfinite(values).any(dim=0)
    safe=torch.where(reachable.unsqueeze(0),values,torch.zeros_like(values))
    return torch.where(reachable,torch.logsumexp(safe,dim=0),torch.full_like(values[0],float('-inf')))


@torch.jit.script
def forward_paths(emissions:torch.Tensor,labels:torch.Tensor,loop:torch.Tensor,advance:torch.Tensor,skip:torch.Tensor):
    mass=torch.full_like(loop,float('-inf'));mass[0]=0.
    negative=torch.full((1,),float('-inf'),device=emissions.device,dtype=emissions.dtype)
    for frame in range(emissions.shape[0]):
        shifted_one=torch.cat((negative,mass[:-1]))
        shifted_two=torch.cat((negative,negative,mass[:-2]))
        choices=torch.stack((mass+loop,shifted_one+advance,shifted_two+skip))
        mass=safe_logsumexp(choices)+emissions[frame].index_select(0,labels)
    return mass


def dense_phone_path_loss(logits,tokens,stay_probabilities,class_weights):
    if (logits.ndim!=2 or logits.shape[0]<1 or logits.shape[1]!=40 or not torch.isfinite(logits).all()
            or any(type(k) is not int or not 0<k<40 for k in tokens)):
        raise ValueError('Expected finite dense scores and supported supplied phones')
    weights=torch.as_tensor(class_weights,device=logits.device,dtype=logits.dtype)
    if weights.shape!=(40,) or not torch.isfinite(weights).all() or (weights<=0).any():raise ValueError('Invalid CE weights')
    # Weighted CE class correction is identical to runtime posterior correction.
    # No Bayes prior division here: emissions remain normalized distributions.
    emissions=(logits-weights.log()).log_softmax(-1)
    if not tokens:return -emissions[:,0].mean()
    if len(tokens)>len(logits):raise ValueError('Fewer frames than required phone states')
    graph=PhoneGraph(tokens,[0]*len(tokens),1,stay_probabilities)
    labels=torch.as_tensor(graph.labels,device=logits.device,dtype=torch.long)
    arrays=[torch.as_tensor(v,device=logits.device,dtype=logits.dtype) for v in (graph.loop,graph.advance,graph.skip)]
    mass=forward_paths(emissions,labels,*arrays)
    # Coarse section may end at its last phone or after its last phone. Both
    # require consuming the entire text; no time labels are selected or saved.
    score=torch.logsumexp(mass[-2:],dim=0)
    value=-score/len(logits)
    if not torch.isfinite(value):raise ValueError('No finite complete canonical-phone path')
    return value
