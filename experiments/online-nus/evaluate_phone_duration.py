"""Score five frozen independently selected duration-decoder regression runs."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import numpy as np
from prepare_muljam import HERE,ROOT,atomic_json,sha256
sys.path.insert(0,str(HERE.parent/'streaming-alignment'))
from evaluate import evaluate_directory


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=HERE/'results/phone-duration-causal-v1')
    parser.add_argument('--selection',type=Path,default=HERE/'results/phone-duration-validation-v1/selection.json')
    parser.add_argument('--receipt',type=Path,default=ROOT/'docs/evidence/2026-10-16/phone-duration-v1.json')
    args=parser.parse_args()
    for name in ('input','selection','receipt'): setattr(args,name,getattr(args,name).resolve())
    if args.receipt.exists(): raise FileExistsError('Preserve frozen quality evidence')
    experiment=json.loads((args.input/'experiment.json').read_text())
    selection=json.loads(args.selection.read_text())
    if experiment['mode']!='selected regression' or experiment['selection_sha256']!=sha256(args.selection):
        raise ValueError('Fixed weak-validation selection required')
    frozen_path=args.input/'frozen.json'; frozen=json.loads(frozen_path.read_text())
    if len(frozen)!=5 or {r['id'] for r in frozen}!={'jam01','jam02','fresh03','fresh08','new01'}:
        raise ValueError('All five regression predictions required before references')
    chosen=selection['selected']
    for row in frozen:
        directory=ROOT/row['output']; metadata=json.loads((directory/'run.json').read_text())
        if (row['kind']!=chosen['kind'] or row['variant']!=chosen['variant'] or metadata['status']!='complete'
                or metadata['experiment_sha256']!=sha256(args.input/'experiment.json')
                or sha256(directory/'run.json')!=row['run_sha256'] or sha256(directory/'events.jsonl')!=row['prediction_sha256']):
            raise ValueError('Selected frozen prediction changed')
    # Human references are opened only after every selected prediction above
    # has completed and its bytes have been verified.
    songs=[]
    for row in frozen:
        directory=ROOT/row['output']; metadata=json.loads((directory/'run.json').read_text())
        report=evaluate_directory(directory,Path(metadata['lyrics']).with_name('reference.json'))
        metrics={k:report[k] for k in ('correct_line_coverage','accuracy_when_predicting','unacquired_lines',
                    'sung_abstention_rate','nonsung_prediction_rate','real_time_factor','end_to_end_seconds')}
        events=[json.loads(line) for line in (directory/'events.jsonl').read_text().splitlines()]
        ages=[event['latest_feature_age'] for event in events if event['latest_feature_age'] is not None]
        buffering={'p50':float(np.quantile(ages,.5)),'p95':float(np.quantile(ages,.95)),'max':max(ages)}
        passed=metrics['correct_line_coverage']>=.85 and (metrics['accuracy_when_predicting'] or 0)>=.95 and metrics['end_to_end_seconds']['p95']<2
        songs.append({**row,'metrics':metrics,'passes_gate':passed,'latest_feature_age_seconds':buffering,
                      'startup_roundtrip_seconds':metadata['startup_roundtrip_seconds'],'head_load_seconds':metadata['head_load_seconds'],
                      'evaluation_sha256':sha256(directory/'evaluation.json')})
        print(json.dumps({'id':row['id'],'metrics':metrics,'passes_gate':passed}),flush=True)
    receipt={'created_utc':datetime.now(timezone.utc).isoformat(),'plan_commit':'1cb31ef','selected':chosen,
             'mode':'Actual received-PCM CPU replay of the one decoder selected on10independent MODEL-labeled validation artists',
             'reference_role':'Human evaluation only after all5selected predictions frozen/hashed; no human fitting or selection',
             'selection_path':str(args.selection.relative_to(ROOT)),'selection_sha256':sha256(args.selection),
             'silver_selection_ranking':[{k:v for k,v in row.items() if k!='songs'} for row in selection['ranking']],
             'frozen_sha256':sha256(frozen_path),'songs':songs,'source_sha256':sha256(__file__),
             'limits':'All5songs are inspected regression data; pretrained overlap unknown; silver teacher may be wrong; path mass is not calibrated correctness.',
             'decision':'passes fixed regression gates; further verification required' if all(row['passes_gate'] for row in songs)
                        else 'rejected for serving; fixed causal regression gate failed'}
    atomic_json(args.receipt,receipt)


if __name__=='__main__': main()
