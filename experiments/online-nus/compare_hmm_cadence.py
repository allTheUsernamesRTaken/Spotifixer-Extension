"""Original context-dependent decoder at24frames; separate frozen scoring."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from prepare_muljam import HERE,ROOT,atomic_json,sha256


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'results/original-forward-cadence-v1')
    parser.add_argument('--deadline',type=float,required=True)
    parser.add_argument('--score',action='store_true')
    args=parser.parse_args(); args.output=args.output.resolve()
    names=('jam01','jam02','fresh03','fresh08','new01')
    control=HERE/'results/transition-map-causal-v2/original'
    original=json.loads((control/names[0]/'run.json').read_text())
    model=Path(original['model_override'])
    binary=HERE/'.build/stream-v10'
    if sha256(model)!=original['model_override_sha256'] or sha256(binary)!=original['binary_sha256']:
        raise ValueError('Original fixed model/decoder binary changed')
    frozen_path=args.output/'frozen.json'
    if not args.score:
        args.output.mkdir(parents=True,exist_ok=True)
        frozen=[]
        for name in names:
            previous=json.loads((control/name/'run.json').read_text())
            output=args.output/name
            if not output.exists():
                subprocess.run([sys.executable,str(HERE/'run.py'),'--audio',str(Path(previous['lyrics']).with_name('audio.wav')),
                    '--lyrics',previous['lyrics'],'--output',str(output),'--frames','24','--stride','.24',
                    '--beam','100','--max-active','3000','--binary','stream-v10','--endpoint-scores','--forward-mass',
                    '--original-forward-weights','--reuse-graph',str(control/name),'--deadline',str(args.deadline)],check=True,cwd=ROOT)
            metadata=json.loads((output/'run.json').read_text())
            if (metadata['status']!='complete' or metadata['events_sha256']!=sha256(output/'events.jsonl')
                    or metadata['graph_sha256']!=previous['graph_sha256'] or metadata['frames_per_chunk']!=24
                    or metadata['binary_sha256']!=previous['binary_sha256'] or not metadata['original_forward_weights']
                    or metadata['model_override'] is not None or metadata['beam']!=100 or metadata['max_active']!=3000
                    or metadata['known_duration_metadata'] is not None or metadata['commit_lag_words'] or sha256(model)!=original['model_override_sha256']):
                raise ValueError('Fixed cadence/model/graph recipe changed')
            frozen.append({'id':name,'output':str(output.relative_to(ROOT)),'run_sha256':sha256(output/'run.json'),
                           'prediction_sha256':sha256(output/'events.jsonl'),'control_run_sha256':sha256(control/name/'run.json')})
            print(json.dumps({'id':name,'status':'complete','events':metadata['events']}),flush=True)
            if sum(p.stat().st_size for p in args.output.rglob('*') if p.is_file())>64*1024**2: raise ValueError('Cadence output cap; preserve outputs')
        if frozen_path.exists() and json.loads(frozen_path.read_text())!=frozen: raise ValueError('Frozen predictions changed')
        if not frozen_path.exists(): atomic_json(frozen_path,frozen)
        atomic_json(args.output/'model-recipe.json',{'plan_commit':'fdad386','original_model_path':str(model),
            'model_sha256':sha256(model),'binary_sha256':sha256(binary),'frames':24,
            'source_sha256':sha256(__file__),'plan_sha256':sha256(HERE/'hmm-cadence-plan-v1.json')})
        print('All5original-HMM24frame predictions frozen before scoring',flush=True)
        return
    receipt_path=ROOT/'docs/evidence/2026-10-16/original-forward-cadence-v1.json'
    if receipt_path.exists(): raise FileExistsError('Preserve frozen evidence')
    frozen=json.loads(frozen_path.read_text())
    if len(frozen)!=5 or {r['id'] for r in frozen}!=set(names): raise ValueError('All5predictions required')
    for row in frozen:
        output=ROOT/row['output']
        if sha256(output/'run.json')!=row['run_sha256'] or sha256(output/'events.jsonl')!=row['prediction_sha256']:
            raise ValueError('Frozen prediction bytes changed')
    sys.path.insert(0,str(HERE.parent/'streaming-alignment'))
    from evaluate import evaluate_directory
    songs=[]
    for row in frozen:
        output=ROOT/row['output']; metadata=json.loads((output/'run.json').read_text())
        report=evaluate_directory(output,Path(metadata['lyrics']).with_name('reference.json'))
        metrics={k:report[k] for k in ('correct_line_coverage','accuracy_when_predicting','unacquired_lines','nonsung_prediction_rate',
                                     'sung_abstention_rate','real_time_factor','end_to_end_seconds')}
        events=[json.loads(line) for line in (output/'events.jsonl').read_text().splitlines()]
        ages=[e['prefix_end']-(e['frames']-1)*.03 for e in events if e['frames']>0]
        passed=metrics['correct_line_coverage']>=.85 and (metrics['accuracy_when_predicting'] or 0)>=.95 and metrics['end_to_end_seconds']['p95']<2
        songs.append({**row,'metrics':metrics,'passes_gate':passed,'startup_roundtrip_seconds':metadata['startup_roundtrip_seconds'],
            'latest_acoustic_age_seconds':{'p50':float(np.quantile(ages,.5)),'p95':float(np.quantile(ages,.95)),'max':max(ages)},
            'evaluation_sha256':sha256(output/'evaluation.json')})
        print(json.dumps({'id':row['id'],'metrics':metrics,'passes_gate':passed}),flush=True)
    receipt={'created_utc':datetime.now(timezone.utc).isoformat(),'plan_commit':'fdad386','mode':'Actual receivedPCM original context-dependent HMM,24frame blocks',
             'reference_role':'Evaluation only after all5predictions frozen; no fitting or confidence changes','frozen_sha256':sha256(frozen_path),
             'model_recipe_sha256':sha256(args.output/'model-recipe.json'),'songs':songs,
             'decision':'passes fixed regression gates; further verification required' if all(r['passes_gate'] for r in songs) else 'rejected for serving; causal quality gate failed'}
    atomic_json(receipt_path,receipt)


if __name__=='__main__': main()
