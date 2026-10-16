"""MODEL-only zero-compute counterfactual; never a selection or latency result."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import numpy as np
from prepare_muljam import HERE,ROOT,atomic_json,sha256
sys.path.insert(0,str(HERE.parent/'streaming-alignment'))
from evaluate import evaluate
from select_phone_duration import line_nll


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=HERE/'results/sofa-head-validation-v1')
    args=parser.parse_args(); target=args.input/'queue-oracle.json'
    if target.exists(): raise FileExistsError('Preserve counterfactual diagnostic')
    selection=json.loads((args.input/'selection.json').read_text())
    frozen=json.loads((args.input/'frozen.json').read_text())
    if selection['frozen_predictions_sha256']!=sha256(args.input/'frozen.json') or len(frozen)!=40:
        raise ValueError('All40predictions and real availability selection required first')
    oracle=json.loads((HERE/'results/phone-vad-oracle-v1/receipt.json').read_text())
    songs=[]
    for row in frozen:
        directory=ROOT/row['output']; run=json.loads((directory/'run.json').read_text())
        if sha256(directory/'events.jsonl')!=row['prediction_sha256'] or sha256(directory/'run.json')!=row['run_sha256']:
            raise ValueError('Frozen predictions changed')
        references=HERE/f'results/phone-duration-validation-v1/{row["id"]}-silver-lines.json'
        previous=next(s for s in oracle['songs'] if s['id']==row['id'])
        if sha256(references)!=previous['model_intervals_sha256']: raise ValueError('MODEL intervals changed')
        events=[json.loads(line) for line in (directory/'events.jsonl').read_text().splitlines()]
        counterfactual=[{**event,'available_at':event['prefix_end'],'inference_start':event['prefix_end'],
            'service_seconds':0.,'inference_seconds':0.,'queue_seconds':0.} for event in events]
        reference=json.loads(references.read_text()); duration=run['audio_info']['duration_seconds']
        report=evaluate(counterfactual,reference,duration)
        songs.append({'id':row['id'],'variant':row['variant'],'counterfactual_nll':line_nll(counterfactual,reference,duration),
            'counterfactual_coverage':report['correct_line_coverage'],'counterfactual_precision':report['accuracy_when_predicting'],
            'actual_max_queue_seconds':max(e['queue_seconds'] for e in events),
            'actual_service_p95':float(np.quantile([e['service_seconds'] for e in events],.95))})
    summary=[{'variant':variant,'mean_counterfactual_nll':float(np.mean([s['counterfactual_nll'] for s in songs if s['variant']==variant])),
        'mean_counterfactual_coverage':float(np.mean([s['counterfactual_coverage'] for s in songs if s['variant']==variant])),
        'max_actual_queue_seconds':max(s['actual_max_queue_seconds'] for s in songs if s['variant']==variant)}
        for variant in ('raw_ctc','raw_edge','vocals_ctc','vocals_edge')]
    receipt={'created_utc':datetime.now(timezone.utc).isoformat(),'mode':'OFFLINE zero-compute counterfactual of frozen received-only predictions',
        'limits':'Removes actual compute and backlog, so NOT first-listen performance or a selectable runtime result. MODEL labels may be wrong. Original events unchanged.',
        'selection_unchanged_sha256':sha256(args.input/'selection.json'),'frozen_predictions_sha256':sha256(args.input/'frozen.json'),
        'reference_role':'MODEL-generated CTM only, no human labels','songs':songs,'summary':summary,'source_sha256':sha256(__file__)}
    atomic_json(target,receipt); print(json.dumps(summary),flush=True)


if __name__=='__main__': main()
