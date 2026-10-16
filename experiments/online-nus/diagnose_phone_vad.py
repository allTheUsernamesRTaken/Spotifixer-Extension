"""Offline MODEL-VAD oracle, validation-only, never a first-listen claim."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import sys
from time import time
import numpy as np
import torch
from prepare_muljam import HERE,ROOT,atomic_json,sha256
from train_dense_phone import load_data
from replay_muljam_ctc import load_head
from phone_tracker import Filter,pronounce
sys.path.insert(0,str(HERE.parent/'streaming-alignment'))
from recovery import append_event,process_lock
from evaluate import evaluate_directory


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort',type=Path,default=HERE/'results/muljam-cohort-v1')
    parser.add_argument('--teacher',type=Path,default=HERE/'results/muljam-dense-teacher-v1')
    parser.add_argument('--training',type=Path,default=HERE/'results/muljam-dense-phone-v1')
    parser.add_argument('--validation',type=Path,default=HERE/'results/phone-duration-validation-v1')
    parser.add_argument('--output',type=Path,default=HERE/'results/phone-vad-oracle-v1')
    parser.add_argument('--deadline',type=float,required=True)
    args=parser.parse_args(); args.output=args.output.resolve(); args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    source=args.output/'source'; source.mkdir()
    for name in ('diagnose_phone_vad.py','phone-vad-oracle-plan-v1.json','phone_tracker.py','train_dense_phone.py','muljam_head.py'):
        shutil.copyfile(HERE/name,source/name)
    data,mean,scale,classes=load_data(args)
    model,checkpoint,result=load_head('linear',args.training)
    if not np.array_equal(mean,checkpoint['mean']) or not np.array_equal(scale,checkpoint['scale']): raise ValueError('Head normalization changed')
    modes=('raw','oracle_blank','oracle_display_gate'); frozen=[]; raw_parity={}
    blank=np.full(40,-40.,dtype=np.float64); blank[0]=0.; blank-=np.logaddexp.reduce(blank)
    for song in data['valid']:
        if time()>=args.deadline: raise TimeoutError('Oracle diagnostic deadline')
        identity=song['id']; control=args.validation/'linear/ctc_raw'/identity
        metadata=json.loads((control/'run.json').read_text())
        if metadata['status']!='complete' or metadata['events_sha256']!=sha256(control/'events.jsonl'):
            raise ValueError('Frozen actual validation clock changed')
        events=[json.loads(line) for line in (control/'events.jsonl').read_text().splitlines()]
        lines=[line.strip() for line in Path(metadata['lyrics']).read_text(encoding='utf-8-sig').splitlines() if line.strip()]
        tokens,line_ids,_=pronounce(lines,classes)
        trackers={mode:Filter(tokens,line_ids,len(lines)) for mode in modes}; frame=0
        with torch.inference_mode(): probabilities=model(song['x'][None])[0].log_softmax(-1).numpy()
        targets=song['y'].numpy(); raw_mismatches=0
        for event in events:
            end=frame+event['new_frames']
            if end>len(probabilities): raise ValueError('Ready acoustic grid exceeds frozen features')
            for index in range(frame,end):
                if index*.03>event['prefix_end']+1e-9: raise ValueError('Future feature frame')
                for mode,tracker in trackers.items():
                    observation=blank if mode=='oracle_blank' and targets[index]==0 else probabilities[index]
                    tracker.step(observation,index*.03)
            for mode,tracker in trackers.items():
                prediction=tracker.predict(event['prefix_end'])
                if mode=='oracle_display_gate' and end and targets[end-1]==0:
                    prediction.update(line_index=None,reason='offline_model_oracle_display_gate')
                if mode=='raw' and prediction['line_index']!=event['line_index']: raw_mismatches+=1
                output=args.output/mode/identity
                output.mkdir(parents=True,exist_ok=True)
                # Reused clocks are diagnostic counterfactuals, not measured
                # deployable inference times; full teacher labels use future.
                reused={k:v for k,v in event.items() if k!='line_log_probabilities'}
                append_event(output/'events.jsonl',{**reused,**prediction,'oracle_role':'offline completed-recording MODEL VAD only'})
            frame=end
        raw_parity[identity]={'events':len(events),'raw_line_mismatches':raw_mismatches}
        if raw_mismatches: raise ValueError('Offline feature control differs from actual received-protocol line choices')
        for mode in modes:
            output=args.output/mode/identity
            run={**metadata,'mode':'offline MODEL-VAD oracle diagnostic; reused actual readiness clock; not first-listen or latency evidence',
                 'oracle_variant':mode,'events_sha256':sha256(output/'events.jsonl'),'actual_control_run_sha256':sha256(control/'run.json'),
                 'head_sha256':result['selected_sha256'],'teacher_manifest_sha256':sha256(args.teacher/'manifest.json')}
            atomic_json(output/'run.json',run)
            frozen.append({'id':identity,'variant':mode,'output':str(output.relative_to(ROOT)),
                           'run_sha256':sha256(output/'run.json'),'prediction_sha256':sha256(output/'events.jsonl')})
        print(json.dumps({'id':identity,'raw_control_exact':True,'oracle_variants':2}),flush=True)
        if sum(p.stat().st_size for p in args.output.rglob('*') if p.is_file())>64*1024**2: raise ValueError('Oracle diagnostic cap')
    if len(frozen)!=30: raise ValueError('All10validation artists required')
    atomic_json(args.output/'frozen.json',frozen)
    # Only MODEL-generated validation CTMs below; no human reference path.
    songs=[]
    for row in frozen:
        directory=ROOT/row['output']
        if sha256(directory/'events.jsonl')!=row['prediction_sha256']: raise ValueError('Frozen diagnostic changed')
        reference=args.validation/f'{row["id"]}-silver-lines.json'
        report=evaluate_directory(directory,reference)
        songs.append({**row,'silver_coverage':report['correct_line_coverage'],'silver_precision':report['accuracy_when_predicting'],
                      'silver_nonsung_predictions':report['nonsung_prediction_rate'],'silver_missed_lines':report['unacquired_lines'],
                      'model_intervals_sha256':sha256(reference)})
    summary={mode:{metric:float(np.mean([r[metric] for r in songs if r['variant']==mode]))
                   for metric in ('silver_coverage','silver_precision','silver_nonsung_predictions','silver_missed_lines')} for mode in modes}
    receipt={'created_utc':datetime.now(timezone.utc).isoformat(),'mode':'Offline MODEL-VAD oracle on10validation artists; unavailable at first listen',
             'reference_role':'model-generated labels/CTM only; no human annotations or fitting','raw_control_parity':raw_parity,
             'clock_limit':'Counterfactual prediction choices reuse baseline measured clocks; no new inference latency or deployment claim',
             'summary':summary,'songs':songs,'frozen_sha256':sha256(args.output/'frozen.json'),
             'source_sha256':{p.name:sha256(p) for p in source.iterdir()}}
    atomic_json(args.output/'receipt.json',receipt); print(json.dumps(summary),flush=True)


if __name__=='__main__':
    with process_lock(HERE.parent/'cached-alignment/results/legacy.lock'): main()
