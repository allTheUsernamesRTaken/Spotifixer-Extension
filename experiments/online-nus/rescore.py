"""Replay causally recorded partial NUS paths with independently measured gating.

No reference annotations are read until predictions are completely saved. Warm
prepared-graph timing is explicit; optional measured cold-start latency includes
actual graph preparation and model initialization. No oracle timing mode here.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter
from tracking import Tracker,Config

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'streaming-alignment'))
from recovery import atomic_json,append_event,sha256
from evaluate import evaluate_directory


def run(args):
    meta=json.loads((args.input/'run.json').read_text())
    if meta['status']!='complete' or sha256(args.input/'events.jsonl')!=meta['events_sha256']:
        raise ValueError('Incomplete or corrupted source observations')
    silence=set(range(1,26))
    config=Config(args.margin,args.silence_hold)
    tracker=Tracker(meta['word_ids'],meta['line_for_word'],silence,config)
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'source').mkdir()
    for name in ['tracking.py','rescore.py']:shutil.copyfile(HERE/name,args.output/'source'/name)
    ready=meta['graph_seconds']+meta['startup_roundtrip_seconds'] if args.cold_start else 0.
    output={**meta,'tracking':asdict(config),'source_run_sha256':sha256(args.input/'run.json'),
            'mode':'causal saved partial observations, measured IPC/compute + gating; '+('measured cold readiness' if args.cold_start else 'preloaded model and prepared lyric graph'),
            'readiness_delay_seconds':ready,'source':str(args.input.resolve())}
    previous=ready
    for sequence,line in enumerate((args.input/'events.jsonl').read_text().splitlines()):
        event=json.loads(line)
        # Initial runner overwrote the true received endpoint with the rounded
        # resampled-PCM sample count on the final fractional packet (21 us).
        # Preserve source bytes and expose this bounded clock canonicalization.
        if event['prefix_end']!=event['window_end']:
            if abs(event['prefix_end']-event['window_end'])>1/16000:
                raise ValueError('PCM/source clock mismatch exceeds one sample')
            event['pcm_prefix_end']=event['prefix_end'];event['prefix_end']=event['window_end']
            output['final_pcm_clock_canonicalized']=True
        tick=perf_counter();prediction=tracker.accept(event);elapsed=perf_counter()-tick
        service=event['service_seconds']+elapsed
        start=max(event['prefix_end'],previous);previous=start+service
        append_event(args.output/'events.jsonl',{**event,**prediction,'sequence':sequence,
                     'inference_start':start,'inference_seconds':service,'service_seconds':service,
                     'queue_seconds':start-event['prefix_end'],'available_at':previous,'tracking_seconds':elapsed})
    output['events_sha256']=sha256(args.output/'events.jsonl')
    atomic_json(args.output/'run.json',output)
    result=evaluate_directory(args.output,args.reference)
    print(json.dumps({k:result[k] for k in ['correct_line_coverage','accuracy_when_predicting','unacquired_lines','real_time_factor','end_to_end_seconds']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['input','output','reference']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--margin',type=float,default=0.);p.add_argument('--silence-hold',type=float,default=.6)
    p.add_argument('--cold-start',action='store_true')
    run(p.parse_args())
