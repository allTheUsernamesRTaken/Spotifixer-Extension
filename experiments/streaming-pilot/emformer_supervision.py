"""Map author sections to the pretrained encoder's40ms streaming frame grid.

Section text remains whole; no word times inferred. A bounded amount of actual
audio after the section is right context, exactly as required at inference.
The old20ms activity proxy is sampled at the nearest frame, still weak evidence.
"""
import math
import numpy as np
import torch
from emformer_model import HOP,SEGMENT,RIGHT


def training_window(record,sample_count,prime_seconds=8.):
    if not 0<=prime_seconds<=8:raise ValueError('Expected0–8s priming')
    # Keep the original global160ms encoder block phase, with at most8s prefix.
    block=SEGMENT*HOP
    start=max(0,math.ceil((record['left']-round(prime_seconds*16000))/block)*block)
    first=max(0,math.ceil((record['left']-start-240)/640))
    last=math.ceil((record['right']-start-240)/640)
    minimum=len(record['targets'])+sum(a==b for a,b in zip(record['targets'],record['targets'][1:]))
    if last<=first or last-first<minimum:raise ValueError('insufficient40msCTCframes')
    main=math.ceil(last/4)*SEGMENT
    end=start+(main+RIGHT-1)*HOP+200
    if end>sample_count:raise ValueError('insufficient_real_right_context')
    return {'start':start,'end':end,'first':first,'last':last,'main_feature_frames':main,
            'priming_seconds':(record['left']-start)/16000,
            'post_section_audio_seconds':(end-record['right'])/16000}


def eligible(corpus,records):
    accepted=[];rejected={}
    for record in records:
        try:
            count=round(corpus.songs[record['id']]['row']['duration_seconds']*16000)
            training_window(record,count)
        except ValueError as error:
            reason=str(error);rejected[reason]=rejected.get(reason,0)+1
        else:accepted.append(record)
    return accepted,rejected


def forward_record(model,corpus,record,device='cpu',prime_seconds=8.):
    full=corpus.audio(record['id'])
    window=training_window(record,len(full),prime_seconds)
    pcm=torch.from_numpy(full[window['start']:window['end']].copy())[None].to(device)
    logits,activity=model(pcm)
    if logits.shape[1]!=window['main_feature_frames']//4:raise ValueError('Encoder output grid mismatch')
    logits=logits[:,window['first']:window['last']]
    activity=activity[:,window['first']:window['last']]
    _,target,source_voice,source_known=corpus.example(record)
    centers=window['start']+240+np.arange(window['first'],window['last'])*640
    indices=np.rint((centers-record['left']-200)/320).astype(np.int64)
    inside=(indices>=0)&(indices<len(source_voice))
    voice=np.zeros(len(indices),dtype=np.float32);known=np.zeros(len(indices),dtype=bool)
    voice[inside]=source_voice[indices[inside]];known[inside]=source_known[indices[inside]]
    return logits,activity,target,voice,known,window
