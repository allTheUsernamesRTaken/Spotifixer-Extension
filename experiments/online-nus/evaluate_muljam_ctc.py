"""Evaluate already-frozen10causal predictions. Only this stage reads references."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
from prepare_muljam import HERE,ROOT,atomic_json,sha256
sys.path.insert(0,str(HERE.parent/'streaming-alignment'))
from evaluate import evaluate_directory


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=HERE/'results/muljam-causal-v1')
    parser.add_argument('--receipt',type=Path,default=ROOT/'docs/evidence/2026-10-16/muljam-ctc-v1.json')
    parser.add_argument('--plan-commit',default='9370a57')
    args=parser.parse_args()
    frozen_path=args.input/'frozen.json'
    frozen=json.loads(frozen_path.read_text())
    expected={(kind,name) for kind in ('linear','temporal') for name in ('jam01','jam02','fresh03','fresh08','new01')}
    if len(frozen)!=10 or {(row['kind'],row['id']) for row in frozen}!=expected:
        raise ValueError('All fixed ten predictions must be frozen before any references')
    for row in frozen:
        directory=ROOT/row['output']
        metadata=json.loads((directory/'run.json').read_text())
        if metadata['status']!='complete' or metadata['events_sha256']!=sha256(directory/'events.jsonl'):
            raise ValueError('Incomplete causal prediction')
        if sha256(directory/'run.json')!=row['run_sha256'] or sha256(directory/'events.jsonl')!=row['prediction_sha256']:
            raise ValueError('Frozen prediction changed')
    # No reference file is read above. Training and decoder cannot be changed
    # in response to the scores produced below without a new declared iteration.
    songs=[]
    for row in frozen:
        directory=ROOT/row['output']
        metadata=json.loads((directory/'run.json').read_text())
        report=evaluate_directory(directory,Path(metadata['lyrics']).with_name('reference.json'))
        metrics={key:report[key] for key in ('correct_line_coverage','accuracy_when_predicting','unacquired_lines',
                  'real_time_factor','end_to_end_seconds','sung_abstention_rate','nonsung_prediction_rate')}
        events=[json.loads(line) for line in (directory/'events.jsonl').read_text().splitlines()]
        feature_ages=sorted(event['latest_feature_age'] for event in events if event.get('latest_feature_age') is not None)
        buffering={'p50':feature_ages[len(feature_ages)//2] if feature_ages else None,
                   'p95':feature_ages[min(len(feature_ages)-1,int(len(feature_ages)*.95))] if feature_ages else None,
                   'max':max(feature_ages) if feature_ages else None}
        passed=(metrics['correct_line_coverage']>=.85 and (metrics['accuracy_when_predicting'] or 0)>=.95
                and metrics['end_to_end_seconds']['p95']<2)
        songs.append({**row,'metrics':metrics,'passes_gate':passed,'evaluation_sha256':sha256(directory/'evaluation.json'),
                      'startup_roundtrip_seconds':metadata['startup_roundtrip_seconds'],'head_load_seconds':metadata['head_load_seconds'],
                      'latest_feature_age_seconds':buffering})
        print(json.dumps({'kind':row['kind'],'id':row['id'],'metrics':metrics,'passes_gate':passed}),flush=True)
    receipt={'created_utc':datetime.now(timezone.utc).isoformat(),'training_plan_commit':args.plan_commit,'decoder_plan_commit':'acce2f9',
             'mode':'causal received-PCM CPU replay; frozen original NUS trunk and weakly trained linear/temporal '+metadata.get('training_objective','line_ctc')+' heads',
             'reference_role':'evaluation only after all10predictions completed/frozen/hashed; never used for fitting/checkpoint selection',
             'data':'64train10validation MulJam weakly labeled artists, excludes all prior benchmark/test artist groups; pretraining overlap unknown',
             'limits':'All5regression songs already inspected. Weak labels may be wrong. Conditional path mass is not calibrated correctness.',
             'frozen_predictions_sha256':sha256(frozen_path),'songs':songs,
             'decision_by_head':{kind:('passes fixed regression gate; further verification still required' if all(row['passes_gate'] for row in songs if row['kind']==kind)
                                    else 'rejected for serving; fixed causal regression gate failed') for kind in ('linear','temporal')}}
    if args.receipt.exists(): raise FileExistsError('Do not overwrite a frozen evidence receipt')
    atomic_json(args.receipt,receipt)


if __name__=='__main__': main()
