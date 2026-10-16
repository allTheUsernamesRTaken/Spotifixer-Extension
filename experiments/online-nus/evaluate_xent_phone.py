"""Score five frozen direct-phoneme replays; no fitting or threshold changes."""
import json
import argparse
from pathlib import Path
import sys
from prepare_muljam import HERE,ROOT,sha256,atomic_json
sys.path.insert(0,str(HERE.parent/'streaming-alignment'))
from evaluate import evaluate_directory


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=HERE/'results/xent-phone-causal-v1')
    parser.add_argument('--receipt',type=Path,default=ROOT/'docs/evidence/2026-10-16/xent-phone-v1.json')
    args=parser.parse_args()
    root=args.input
    path=root/'frozen.json'
    frozen=json.loads(path.read_text())
    if len(frozen)!=5 or {row['id'] for row in frozen}!={'jam01','jam02','fresh03','fresh08','new01'}:
        raise ValueError('All fixed five predictions required before references')
    for row in frozen:
        output=ROOT/row['output']
        metadata=json.loads((output/'run.json').read_text())
        if metadata['status']!='complete' or sha256(output/'run.json')!=row['run_sha256'] or sha256(output/'events.jsonl')!=row['prediction_sha256']:
            raise ValueError('Frozen predictions changed')
    # All predictions verified above. Only now open evaluation references.
    songs=[]
    for row in frozen:
        output=ROOT/row['output']
        metadata=json.loads((output/'run.json').read_text())
        report=evaluate_directory(output,Path(metadata['lyrics']).with_name('reference.json'))
        metrics={k:report[k] for k in ('correct_line_coverage','accuracy_when_predicting','unacquired_lines','real_time_factor',
                                     'end_to_end_seconds','sung_abstention_rate','nonsung_prediction_rate')}
        passed=(metrics['correct_line_coverage']>=.85 and (metrics['accuracy_when_predicting'] or 0)>=.95 and metrics['end_to_end_seconds']['p95']<2)
        songs.append({**row,'metrics':metrics,'passes_gate':passed,'evaluation_sha256':sha256(output/'evaluation.json')})
        print(json.dumps({'id':row['id'],'metrics':metrics,'passes_gate':passed}),flush=True)
    verification=HERE/'results/xent-phone-v1/receipt.json'
    receipt={'plan_commit':'edc23a6','mode':'actual received-PCM pretrained xent->basephone aggregation; direct fixed prefix filter',
             'reference_role':'evaluation only after all five predictions frozen/hashed; no fitting or gate changes',
             'verification_path':str(verification.relative_to(ROOT)),'verification_sha256':sha256(verification),
             'frozen_sha256':sha256(path),'songs':songs,'pretraining_overlap':'unknown',
             'decision':'passes fixed regression gates; further verification required' if all(row['passes_gate'] for row in songs)
                        else 'rejected for serving; fixed causal quality gate failed'}
    target=args.receipt
    if target.exists(): raise FileExistsError('Do not overwrite evidence')
    atomic_json(target,receipt)


if __name__=='__main__': main()
