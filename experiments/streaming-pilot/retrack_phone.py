"""Frozen received phones, separate tracking-cost remeasurement and null test.

Acoustic costs/readiness inherited, not new live/capture/runtime evidence. The
optional zero log-ratio test asks whether supplied-lyric likelihood exceeds the
training unigram null, whose per-frame ratio equals1 after prior correction.
It cannot turn conditional path mass into calibrated correctness.
"""
import argparse
import json
from pathlib import Path
import shutil
from time import time,perf_counter
import numpy as np
from data import HERE,atomic_json,sha256
from phone_alignment import PhoneTracker,Config
from nus48e import CLASSES
from recovery import append_event,utc_now


def retrack(args):
    if time()>=args.deadline:raise TimeoutError('Work-period deadline')
    run=json.loads((args.replay/'run.json').read_text())
    if run.get('architecture') in ('mel_phone_sequence_ctc','mel_phone_onset_events'):
        raise ValueError('Sequence CTC blank or phone-onset event0 cannot be retracked as dense silence')
    if str(run.get('architecture','')).startswith('mel_phone_onset_hmm_'):
        raise ValueError('Use explicit same-head learned/fixed onset-HMM control; generic dense retracking would discard transition semantics')
    if (run['status']!='complete' or sha256(args.replay/'events.jsonl')!=run['events_sha256']
            or sha256(args.replay/'emissions.npz')!=run['emissions_sha256']
            or sha256(args.replay/'pronunciations.json')!=run['pronunciation_sha256']
            or sha256(args.replay/'statistics.json')!=run['statistics_sha256']):raise ValueError('Frozen source mismatch')
    original=[json.loads(r) for r in (args.replay/'events.jsonl').read_text().splitlines()]
    with np.load(args.replay/'emissions.npz',allow_pickle=False) as data:
        probs=data['log_probs'];voice=data['voice'];times=data['times'];ends=data['packet_frame_ends']
    if ends.shape!=(len(original),) or ends[-1]!=len(times) or probs.shape!=(len(times),40):raise ValueError('Invalid received frame index')
    pronunciation=json.loads((args.replay/'pronunciations.json').read_text())
    tokens=[];lines=[]
    for row in pronunciation['words']:
        tokens.extend(CLASSES.index(p) for p in row['phones']);lines.extend([row['line']]*len(row['phones']))
    tracker=PhoneTracker(tokens,lines,max(lines)+1,json.loads((args.replay/'statistics.json').read_text()),Config())
    args.output.mkdir(exist_ok=False,parents=True);source=args.output/'source';source.mkdir()
    for name in ('retrack_phone.py','phone_alignment.py','nus48e.py'):shutil.copyfile(HERE/name,source/name)
    result={**run,'status':'running','started_at':utc_now(),
        'mode':'frozen received phone replay; inherited acoustic costs/readiness, newly timed tracking',
        'parent_replay':str(args.replay.resolve()),'parent_run_sha256':sha256(args.replay/'run.json'),
        'null_gate_enabled':args.null_gate,'source_sha256':{p.name:sha256(p) for p in source.iterdir()},
        'limitations':'Not fresh acoustic/capture measurement. Optional null gate is a stricter diagnostic; thresholds/acceptance criteria otherwise unchanged.'}
    for key in ('emissions_sha256','pronunciation_sha256','statistics_sha256','events_sha256','events','finished_at'):result.pop(key,None)
    atomic_json(args.output/'run.json',result);(args.output/'events.jsonl').touch()
    previous=run['readiness_seconds'];left=0;count=0
    for event,right in zip(original,ends):
        if time()>=args.deadline:result['status']='deadline_stopped';break
        start=perf_counter();prediction=tracker.accept(probs[left:right],voice[left:right],times[left:right],event['prefix_end'])
        if args.null_gate and (prediction['rolling_match_log_ratio'] is None or prediction['rolling_match_log_ratio']<=0):
            prediction.update(line_index=None,reason='abstain_lyric_not_above_unigram_null')
        tracking=perf_counter()-start;service=event.get('preprocess_seconds',0.)+event['inference_seconds']+tracking
        begin=max(event['prefix_end'],previous)
        updated={**event,**prediction,'tracking_seconds':tracking,'service_seconds':service,'queue_seconds':begin-event['prefix_end'],
            'inference_start':begin,'available_at':begin+service}
        append_event(args.output/'events.jsonl',updated);previous=updated['available_at'];left=right;count+=1
    result.update(status='complete' if result['status']=='running' else result['status'],finished_at=utc_now(),events=count,
        events_sha256=sha256(args.output/'events.jsonl'))
    atomic_json(args.output/'run.json',result);print(json.dumps({'status':result['status'],'events':count,'null_gate':args.null_gate}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--null-gate',action='store_true');parser.add_argument('--deadline',type=float,required=True);retrack(parser.parse_args())
