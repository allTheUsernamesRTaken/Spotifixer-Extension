"""Original human phone intervals sampled at the40ms encoder frame centers."""
from functools import lru_cache
import numpy as np
import torch
from emformer_supervision import training_window
from nus48e import parse_annotations,label_centers


class EmformerPhoneData:
    def __init__(self,corpus):self.corpus=corpus

    @lru_cache(maxsize=48)
    def intervals(self,identity):
        song=self.corpus.songs[identity]
        return parse_annotations(song['audio'].with_name('phones.txt').read_text(encoding='utf-8-sig'),song['row']['duration_seconds'])

    def example(self,record,backgrounds=None,rng=None,profile=None):
        identity=record['id'];left=record['first']*320;right=(record['first']+record['frames']-1)*320+400
        source=self.corpus.audio(identity);window=training_window({'left':left,'right':right,'targets':[]},len(source))
        target=source[left:window['end']].copy();prefix=source[window['start']:left].copy()
        if profile is not None:
            if backgrounds is None or rng is None:raise ValueError('Overlay requires explicit training source/RNG')
            target,prefix,_=backgrounds.mix(target,prefix,rng,profile)
        pcm=np.r_[prefix,target].astype(np.float32)
        centers=(window['start']+240+np.arange(window['first'],window['last'])*640)/16000
        labels,known=label_centers(self.intervals(identity),centers)
        return pcm,labels,known,{**window,'id':identity,'source_dense20ms_record':record,
            'center_seconds':centers.tolist(),'profile':profile,
            'scope':'direct human intervals at native encoder centers; real right-context samples, no invented or nearest-neighbor phone boundaries'}

    def eligible(self,records):
        accepted=[];rejected={}
        for record in records:
            try:
                _,_,known,_=self.example(record)
                if not known.any():raise ValueError('no_known_native_phone_centers')
            except ValueError as error:rejected[str(error)]=rejected.get(str(error),0)+1
            else:accepted.append(record)
        return accepted,rejected


def phone_forward(model,data,record,weights,device='cpu',backgrounds=None,rng=None,profile=None):
    pcm,target,known,metadata=data.example(record,backgrounds,rng,profile)
    logits,activity=model(torch.from_numpy(pcm)[None].to(device))
    logits=logits[0,metadata['first']:metadata['last']];activity=activity[0,metadata['first']:metadata['last']]
    if logits.shape!=(len(target),40) or activity.shape!=(len(target),):raise ValueError('Changed native phone grid')
    labels=torch.from_numpy(target).to(device);mask=torch.from_numpy(known).to(device)
    ce=torch.nn.functional.cross_entropy(logits,labels,weight=weights,ignore_index=-100)
    voice=torch.nn.functional.binary_cross_entropy_with_logits(activity[mask],(labels[mask]>0).float())
    value=ce+.1*voice
    if not torch.isfinite(value):raise ValueError('Nonfinite native human-frame loss')
    predictions=logits.detach().argmax(-1)
    matrix=torch.bincount(labels[mask]*40+predictions[mask],minlength=1600).reshape(40,40).cpu().numpy()
    return value,{'confusion':matrix,'metadata':metadata,'voice_loss':float(voice.detach())}
