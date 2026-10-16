"""Verify additive display precision without rewriting frozen historical scores."""
import json
from pathlib import Path
import sys
from evaluate import evaluate
from recovery import atomic_json,sha256

ROOT=Path(__file__).resolve().parents[2]
NUS=ROOT/'experiments/online-nus'


def main():
    output=ROOT/'docs/evidence/2026-10-16/display-precision-contract-v1.json'
    if output.exists(): raise FileExistsError('Preserve completed metric contract')
    jobs=[(NUS/'results/sofa-head-validation-v1',NUS/'results/sofa-head-validation-v1/selection.json',False),
          (NUS/'results/sofa-head-causal-v1',ROOT/'docs/evidence/2026-10-16/sofa-head-causal-v1.json',True)]
    checked=[]
    for experiment,receipt_path,human in jobs:
        receipt=json.loads(receipt_path.read_text()); frozen=json.loads((experiment/'frozen.json').read_text())
        if sha256(experiment/'frozen.json')!=receipt['frozen_predictions_sha256']: raise ValueError('Frozen prediction set changed')
        for row in frozen:
            directory=ROOT/row['output']; run=json.loads((directory/'run.json').read_text())
            if (sha256(directory/'events.jsonl')!=row['prediction_sha256'] or sha256(directory/'run.json')!=row['run_sha256']
                    or run['status']!='complete'): raise ValueError('Frozen prediction changed')
            old=next(item for item in receipt['songs'] if (item['id'],item['variant'])==(row['id'],row['variant']))
            if sha256(directory/'evaluation.json')!=old['evaluation_sha256']: raise ValueError('Historical score changed')
            before=json.loads((directory/'evaluation.json').read_text())
            references=Path(run['lyrics']).with_name('reference.json') if human else NUS/f'results/phone-duration-validation-v1/{row["id"]}-silver-lines.json'
            events=[json.loads(line) for line in (directory/'events.jsonl').read_text().splitlines()]
            after=evaluate(events,json.loads(references.read_text()),run['audio_info']['duration_seconds'])
            if any(after[key]!=value for key,value in before.items()): raise ValueError('Old evaluation field changed')
            if after['display_precision'] is not None and not 0<=after['display_precision']<=1+1e-9:
                raise ValueError('Display precision outside probability range')
            checked.append({'id':row['id'],'variant':row['variant'],'old_evaluation_sha256':old['evaluation_sha256'],
                'all_old_fields_exact':True,'displayed_seconds':after['displayed_seconds'],
                'display_precision':after['display_precision'],'reference_role':'human evaluation only' if human else 'MODEL evaluation only'})
    if len(checked)!=45: raise ValueError('All40validation+5regression historical scores required')
    atomic_json(output,{'passed':True,'mode':'Additive evaluator contract, frozen original predictions/scores unchanged',
        'checked':checked,'source_sha256':{'evaluate.py':sha256(Path(__file__).with_name('evaluate.py')),
            'verify_display_precision.py':sha256(__file__)},'limits':'Re-evaluation only; not new model quality evidence or human fitting'})
    print(json.dumps({'passed':True,'unchanged_historical_scores':len(checked),'output':str(output)}))


if __name__=='__main__': main()
