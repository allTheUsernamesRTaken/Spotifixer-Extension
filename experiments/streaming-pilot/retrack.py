"""Separate tracker diagnosis using frozen received acoustic observations.

Acoustic service costs come from the original measured replay; tracking is timed
again. This is a replay of emissions, not a new live/capture/model measurement.
No timing references accepted. Freeze predictions before the evaluator runs.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
from time import perf_counter,time
import numpy as np
from data import HERE,atomic_json,sha256
from evaluate import validate_events
from recovery import append_event,utc_now
from tracker import Config,Tracker


def retrack(args):
    if time()>=args.deadline:raise TimeoutError('Work-period deadline')
    run=json.loads((args.replay/'run.json').read_text())
    if run['status']!='complete' or run.get('emissions_sha256')!=sha256(args.replay/'emissions.npz'):
        raise ValueError('Expected complete replay with hash-matched acoustic observations')
    if run['events_sha256']!=sha256(args.replay/'events.jsonl'):raise ValueError('Original events changed')
    lyrics=Path(run['lyrics'])
    if sha256(lyrics)!=run['lyrics_sha256']:raise ValueError('Plain lyric input changed')
    lines=[line.strip() for line in lyrics.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    original=[json.loads(line) for line in (args.replay/'events.jsonl').read_text().splitlines()]
    if not original:raise ValueError('Need nonempty measured packet events')
    validate_events(original,run['audio_info']['duration_seconds'],len(lines))
    with np.load(args.replay/'emissions.npz',allow_pickle=False) as archive:
        probs=archive['log_probs'];voice=archive['voice'];times=archive['times'];ends=archive['packet_frame_ends']
    if (probs.shape!=(len(times),29) or voice.shape!=times.shape or ends.shape!=(len(original),)
            or ends.dtype.kind not in ('i','u') or np.any(np.diff(ends)<0) or ends[-1]!=len(times)):
        raise ValueError('Invalid received packet/frame index')
    args.output.mkdir(parents=True,exist_ok=False);source=args.output/'source';source.mkdir()
    for name in ('retrack.py','tracker.py','corpus.py'):shutil.copyfile(HERE/name,source/name)
    config=Config(line_mass=args.line_mass,voice_probability=args.voice_probability,lexical_probability=args.lexical_probability)
    tracker=Tracker(lines,config)
    result={**run,'status':'running','mode':'replay of frozen received emissions; acoustic costs from original, freshly timed tracking',
        'started_at':utc_now(),'tracker_config':asdict(config),'source_sha256':{p.name:sha256(p) for p in source.iterdir()},
        'emission_source':str(args.replay.resolve()),'emission_source_run_sha256':sha256(args.replay/'run.json'),
        'emission_source_sha256':run['emissions_sha256'],
        'emission_source_events_sha256':sha256(args.replay/'events.jsonl'),
        'limitations':'Not a fresh acoustic/live-browser measurement. Replay includes original cold readiness and acoustic costs, new tracking cost; references must enter only after predictions frozen.'}
    for key in ('events_sha256','emissions_sha256','emissions_meaning','finished_at','events','received_seconds'):result.pop(key,None)
    atomic_json(args.output/'run.json',result);(args.output/'events.jsonl').touch()
    previous=run['readiness_seconds'];left=0;count=0
    for original_event,right in zip(original,ends):
        if time()>=args.deadline:result['status']='deadline_stopped';break
        endpoint=original_event['prefix_end']
        begin=perf_counter();prediction=tracker.accept(probs[left:right],voice[left:right],times[left:right],endpoint)
        tracking=perf_counter()-begin
        acoustic=original_event['inference_seconds'];preprocess=original_event.get('preprocess_seconds',0.)
        service=acoustic+preprocess+tracking;start=max(endpoint,previous)
        event={'sequence':count,'prefix_end':endpoint,'window_start':original_event['window_start'],'window_end':endpoint,
            'inference_start':start,'inference_seconds':acoustic,'preprocess_seconds':preprocess,
            'tracking_seconds':tracking,'service_seconds':service,'queue_seconds':start-endpoint,
            'available_at':start+service,'latest_acoustic_time':float(times[right-1]) if right>left else None,**prediction}
        append_event(args.output/'events.jsonl',event);previous=event['available_at'];left=right;count+=1
    result.update(status='complete' if result['status']=='running' else result['status'],finished_at=utc_now(),
                  events=count,received_seconds=original[count-1]['prefix_end'] if count else 0.,
                  events_sha256=sha256(args.output/'events.jsonl'))
    atomic_json(args.output/'run.json',result)
    print(json.dumps({'status':result['status'],'events':count,'tracker_config':asdict(config)}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--line-mass',type=float,default=.95);parser.add_argument('--voice-probability',type=float,default=.6)
    parser.add_argument('--lexical-probability',type=float,default=.2);parser.add_argument('--deadline',type=float,required=True)
    args=parser.parse_args()
    if not all(0<value<=1 for value in (args.line_mass,args.voice_probability,args.lexical_probability)):parser.error('Invalid gate threshold')
    retrack(args)
