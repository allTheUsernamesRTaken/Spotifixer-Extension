"""Complete latent phone paths with directly learned onset/voice transitions.

Human words supply canonical phones; their positions remain latent. Dense
posteriors are normalized after undoing CE weights. No Bayes prior division is
used in this training probability. Runtime adds its declared frame-prior
correction when matching supplied lyrics. Latent paths are never timing gold.
"""
import math
import torch
from phone_hmm_loss import safe_logsumexp


@torch.jit.script
def dynamic_forward_paths(emissions:torch.Tensor,labels:torch.Tensor,log_voice:torch.Tensor,log_gap:torch.Tensor,
                          log_onset:torch.Tensor,log_no_onset:torch.Tensor):
    count=labels.shape[0];mass=emissions.new_full((count,),float('-inf'));mass[0]=0.
    negative=emissions.new_full((1,),float('-inf'))
    for frame in range(emissions.shape[0]):
        enter=log_voice[frame]+log_onset[frame];hold_phone=log_voice[frame]+log_no_onset[frame]
        hold_gap=torch.logaddexp(log_gap[frame],hold_phone)
        loop=hold_gap.expand(count).clone();loop[1::2]=hold_phone;loop[-2]=log_voice[frame];loop[-1]=0.
        advance=emissions.new_full((count,),float('-inf'));advance[1::2]=enter;advance[2::2]=log_gap[frame]
        skip=emissions.new_full((count,),float('-inf'));skip[3::2]=enter
        shifted_one=torch.cat((negative,mass[:-1]));shifted_two=torch.cat((negative,negative,mass[:-2]))
        mass=safe_logsumexp(torch.stack((mass+loop,shifted_one+advance,shifted_two+skip)))+emissions[frame].index_select(0,labels)
    return mass


def onset_phone_path_loss(dense,onset_logits,voice_logits,tokens,class_weights,positive_weight):
    if (dense.ndim!=2 or dense.shape[0]<1 or dense.shape[1]!=40 or onset_logits.shape!=dense.shape[:1]
            or voice_logits.shape!=dense.shape[:1] or not all(torch.isfinite(value).all() for value in (dense,onset_logits,voice_logits))
            or any(type(k) is not int or not 0<k<40 for k in tokens)):
        raise ValueError('Expected finite aligned dense/onset/voice scores and canonical phones')
    if not math.isfinite(positive_weight) or positive_weight<=0:raise ValueError('Invalid original onset positive weight')
    weights=torch.as_tensor(class_weights,device=dense.device,dtype=dense.dtype)
    if weights.shape!=(40,) or not torch.isfinite(weights).all() or (weights<=0).any():raise ValueError('Invalid dense CE weights')
    posterior=(dense-weights.log()).log_softmax(-1)
    if not tokens:return -posterior[:,0].mean()+onset_logits.sum()*0+voice_logits.sum()*0
    if len(tokens)>len(dense):raise ValueError('Fewer frames than required canonical phones')
    labels=torch.zeros(2*len(tokens)+1,dtype=torch.long,device=dense.device)
    labels[1::2]=torch.tensor(tokens,dtype=torch.long,device=dense.device)
    adjusted=onset_logits-math.log(positive_weight)
    mass=dynamic_forward_paths(posterior,labels,torch.nn.functional.logsigmoid(voice_logits),
        torch.nn.functional.logsigmoid(-voice_logits),torch.nn.functional.logsigmoid(adjusted),torch.nn.functional.logsigmoid(-adjusted))
    result=-torch.logsumexp(mass[-2:],dim=0)/len(dense)
    if not torch.isfinite(result):raise ValueError('No finite complete onset-guided canonical path')
    return result
