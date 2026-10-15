"""Completed-recording singing CTC alternative to the heavy legacy cache helper.

Whole recording is available; symmetric acoustic context and final-state CTC
backtrace are offline only. References enter only after alignment is saved.
"""
import argparse
import json
import math
from pathlib import Path
import re
import sys
from time import perf_counter
import wave
import numpy as np
from scipy.signal import resample_poly
from acoustic import HERE,ROOT
from backend import AcousticModel
from recovery import atomic_json,sha256,process_lock
from timeline import score
from evaluate import validate_reference_text


def main(args):
    import torch,torchaudio
    started=perf_counter()
    backend=AcousticModel("singing",separate=True)
    torch.cuda.synchronize(); loaded=perf_counter()-started
    jobs=json.loads((HERE.parent/"streaming-alignment/configs/development.json").read_text())["jobs"][:2]
    for job in jobs:
        name=job["id"].split('-')[0]
        output=args.output/name; output.mkdir(parents=True,exist_ok=False)
        lines=[x.strip() for x in (ROOT/job["lyrics"]).read_text(encoding="utf-8-sig").splitlines() if x.strip()]
        groups=[re.findall(r"[A-Za-z]+(?:['’][A-Za-z]+)*",line) for line in lines]
        words=[word.replace('’',"'").upper() for group in groups for word in group]
        labels={label:index for index,label in enumerate(backend.labels)}
        targets=[labels[c] for c in '|'.join(words)]
        with wave.open(str(ROOT/job["audio"]),'rb') as source:
            rate,channels=source.getframerate(),source.getnchannels()
            pcm=np.frombuffer(source.readframes(source.getnframes()),dtype='<i2').reshape(-1,channels).astype(np.float32).mean(1)/32768
        divisor=math.gcd(rate,16000)
        pcm=resample_poly(pcm,16000//divisor,rate//divisor).astype(np.float32)
        duration=len(pcm)/16000
        start=perf_counter(); pieces=[]
        frames=(len(pcm)-400)//320+1
        for first in range(0,frames,1000):
            if __import__('time').time()>=args.deadline: raise TimeoutError("Work-period deadline reached")
            left=max(0,first-100)*320
            right=min(len(pcm),(first+1100)*320+400)
            logits=backend.infer(pcm[left:right])
            offset=first-left//320; wanted=min(1000,frames-first)
            pieces.append(logits[offset:offset+wanted])
        emissions=np.concatenate(pieces)
        if len(emissions)!=frames: raise ValueError("Acoustic grid changed")
        with torch.inference_mode():
            aligned,scores=torchaudio.functional.forced_align(torch.from_numpy(emissions)[None].cuda(),torch.tensor([targets],dtype=torch.int32,device='cuda'),blank=0)
            spans=torchaudio.functional.merge_tokens(aligned[0],scores[0].exp(),blank=0)
        if [x.token for x in spans]!=targets: raise ValueError("CTC omitted lyric characters")
        segments=[]; offset=0
        for line,group in zip(lines,groups):
            result=[]
            for word in group:
                length=len(word); selected=spans[offset:offset+length]
                result.append({"word":word,"start":selected[0].start*.02+.0125,
                               "end":min(duration,selected[-1].end*.02+.0125)})
                offset+=length+1
            segments.append({"text":line,"start":result[0]['start'],"end":result[-1]['end'],"words":result})
        torch.cuda.synchronize(); elapsed=perf_counter()-start
        atomic_json(output/'alignment.json',{'segments':segments,'mode':'offline completed recording; symmetric context; no first-listen claim'})
        atomic_json(output/'run.json',{'model':'DALI-adapted singing CTC + rolling symmetric Demucs','duration':duration,'pipeline_seconds_excluding_shared_load':elapsed,
                    'shared_load_seconds':loaded,'audio_sha256':sha256(ROOT/job['audio']),'source_sha256':sha256(Path(__file__)),
                    'checkpoint_sha256':sha256(backend.checkpoint),'backend_sha256':sha256(HERE/'backend.py')})
        reference=json.loads((ROOT/job['reference']).read_text()); validate_reference_text(reference,lines)
        boundaries=sorted({0.,duration,*[s[k] for s in segments for k in ['start','end']]})
        events=[]
        for t in boundaries:
            indices=[i for i,s in enumerate(segments) if s['start']<=t<s['end']]
            events.append({'model_time':t,'source_prefix_end':t,'compute_available_at':t,'visible_at':t,'line_index':indices[-1] if indices else None})
        result=score(events,reference,duration,0); result['mode']='offline ideal cached replay, not first-listen'
        atomic_json(output/'evaluation.json',result)
        print(json.dumps({'song':name,'pipeline_seconds_excluding_load':elapsed,'coverage':result['correct_line_coverage'],'precision':result['accuracy_when_predicting'],'unacquired':result['unacquired_lines']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output',type=Path,required=True);p.add_argument('--deadline',type=float,required=True)
    a=p.parse_args()
    with process_lock(HERE.parent/'streaming-alignment/results/gpu.lock'): main(a)
