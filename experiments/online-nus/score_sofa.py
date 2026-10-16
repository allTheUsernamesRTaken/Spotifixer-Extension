"""Select with independent MODEL intervals, or score frozen human regression."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import numpy as np
from prepare_muljam import HERE,ROOT,atomic_json,sha256
from select_phone_duration import line_nll
sys.path.insert(0,str(HERE.parent/'streaming-alignment'))
from evaluate import evaluate_directory


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--human-regression',action='store_true')
    parser.add_argument('--family',choices=('ctc','heads','adapted'),default='ctc')
    parser.add_argument('--selection',type=Path)
    parser.add_argument('--receipt',type=Path)
    args=parser.parse_args(); args.input=args.input.resolve()
    heads=args.family!='ctc'; adapted=args.family=='adapted'
    plan=HERE/('sofa-adaptation-plan-v1.json' if adapted else 'sofa-frame-plan-v1.json' if heads else 'sofa-causal-plan-v1.json')
    variants=('head','full') if adapted else ('raw_ctc','raw_edge','vocals_ctc','vocals_edge') if heads else ('context0','context240')
    if args.selection is None: args.selection=HERE/('results/sofa-adapted-validation-v1/selection.json' if adapted else 'results/sofa-head-validation-v1/selection.json' if heads else 'results/sofa-validation-v2/selection.json')
    if args.receipt is None: args.receipt=ROOT/('docs/evidence/2026-10-16/sofa-adapted-causal-v1.json' if adapted else 'docs/evidence/2026-10-16/sofa-head-causal-v1.json' if heads else 'docs/evidence/2026-10-16/sofa-causal-v1.json')
    frozen_path=args.input/'frozen.json'; frozen=json.loads(frozen_path.read_text())
    experiment=json.loads((args.input/'experiment.json').read_text())
    if experiment['plan_sha256']!=sha256(plan): raise ValueError('Frozen SOFA plan changed')
    if args.human_regression:
        target=args.receipt
        selection=json.loads(args.selection.read_text())
        if experiment['mode']!='selected regression' or experiment['selection_sha256']!=sha256(args.selection):
            raise ValueError('Frozen independent context selection required')
        expected={(selection['selected'],identity) for identity in ('jam01','jam02','fresh03','fresh08','new01')}
    else:
        target=args.input/'selection.json'
        validation=HERE/'results/phone-duration-validation-v1'
        original_selection=json.loads((validation/'selection.json').read_text())
        parameters=json.loads((HERE/'results/phone-duration-v1/parameters.json').read_text())
        if experiment['mode']!='validation' or sha256(validation/'selection.json')!='c8de2a3a57edc26d6835f6ca9111333b9a14f0292e32bf64554248b8fb7e7d91':
            raise ValueError('Verified MODEL validation intervals required')
        expected={(context,identity) for context in variants for identity in parameters['validation_ids_not_fitted']}
    if target.exists(): raise FileExistsError('Preserve completed selection/evidence')
    if len(frozen)!=len(expected) or {(row['variant'],row['id']) for row in frozen}!=expected:
        raise ValueError('All fixed SOFA predictions required before any timing scoring')
    for row in frozen:
        directory=ROOT/row['output']; metadata=json.loads((directory/'run.json').read_text())
        if (metadata['status']!='complete' or metadata['experiment_sha256']!=sha256(args.input/'experiment.json')
                or sha256(directory/'run.json')!=row['run_sha256'] or sha256(directory/'events.jsonl')!=row['prediction_sha256']
                or sha256(Path(metadata['lyrics']))!=metadata['lyrics_sha256']):
            raise ValueError('Frozen prediction/input changed')
    # No timing interval file is opened before every prediction is verified.
    songs=[]
    for row in frozen:
        directory=ROOT/row['output']; metadata=json.loads((directory/'run.json').read_text())
        if args.human_regression:
            references=Path(metadata['lyrics']).with_name('reference.json')
        else:
            references=validation/f'{row["id"]}-silver-lines.json'
            # These generated interval hashes were frozen by the previous
            # independent validation; human paths are never inferred here.
            old=next(value for value in original_selection['ranking'][0]['songs'] if value['id']==row['id'])
            if old['id']!=row['id']: raise ValueError('Missing MODEL interval identity')
            teacher=original_selection['model_interval_provenance'][row['id']]
            if sha256(ROOT/teacher['ctm_path'])!=teacher['ctm_sha256']: raise ValueError('MODEL CTM changed')
            oracle=json.loads((HERE/'results/phone-vad-oracle-v1/receipt.json').read_text())
            old_interval=next(value for value in oracle['songs'] if value['id']==row['id'])
            if sha256(references)!=old_interval['model_intervals_sha256']: raise ValueError('Frozen MODEL line intervals changed')
        report=evaluate_directory(directory,references)
        metrics={k:report[k] for k in ('correct_line_coverage','accuracy_when_predicting','unacquired_lines','sung_abstention_rate',
                    'nonsung_prediction_rate','real_time_factor','end_to_end_seconds','display_precision','displayed_seconds')}
        events=[json.loads(line) for line in (directory/'events.jsonl').read_text().splitlines()]
        ages=[e['latest_feature_age'] for e in events if e['latest_feature_age'] is not None]
        item={**row,'metrics':metrics,'latest_feature_age_seconds':{'p50':float(np.quantile(ages,.5)),'p95':float(np.quantile(ages,.95)),'max':max(ages)},
            'startup_roundtrip_seconds':metadata['startup_roundtrip_seconds'],'evaluation_sha256':sha256(directory/'evaluation.json')}
        if args.human_regression:
            item['passes_gate']=metrics['correct_line_coverage']>=.85 and (metrics['accuracy_when_predicting'] or 0)>=.95 and metrics['end_to_end_seconds']['p95']<2
            if adapted: item['passes_gate']=item['passes_gate'] and (metrics['display_precision'] or 0)>=.95
        else: item['negative_log_line_mass']=line_nll(events,json.loads(references.read_text()),metadata['audio_info']['duration_seconds'])
        songs.append(item)
        print(json.dumps({k:v for k,v in item.items() if k in ('id','variant','metrics','negative_log_line_mass','passes_gate')}),flush=True)
    receipt={'created_utc':datetime.now(timezone.utc).isoformat(),'plan_commit':'a24451b' if adapted else 'dc2926a' if heads else '8b38ea7','plan_sha256':experiment['plan_sha256'],
        'frozen_predictions_sha256':sha256(frozen_path),'experiment_sha256':sha256(args.input/'experiment.json'),'songs':songs,'source_sha256':sha256(__file__),
        'evaluation_source_sha256':sha256(HERE.parent/'streaming-alignment/evaluate.py'),
        'nll_source_sha256':sha256(HERE/'select_phone_duration.py')}
    if adapted:
        receipt.update(display_precision_gate=.95,legacy_precision_denominator='predicted sung seconds',
            display_precision_denominator='all physically displayed seconds, including lyric gaps',
            amendments_sha256={n:sha256(HERE/n) for n in ('sofa-edge-label-amendment-v1.json',
                'display-precision-amendment-v1.json','display-precision-union-amendment-v1.json','sofa-line-gap-amendment-v1.json')})
    if args.human_regression:
        receipt.update(mode=('Actual receivedPCM SOFA selected frontend/head replay' if heads else 'Actual receivedPCM SOFA selected rightcontext replay')+', human evaluation only after all5frozen',
            reference_role='Human evaluation only; never fitting/selection',selection_sha256=sha256(args.selection),selected=selection['selected'],
            limits='Previously inspected regression; pretrained overlap unknown; actual live Spotify not tested; cold startup separately reported',
            decision='passes fixed regression gates; further verification required' if all(row['passes_gate'] for row in songs) else 'rejected for serving; causal quality gate failed')
    else:
        ranking=sorted([{'variant':variant,'mean_per_song_sung_line_nll':float(np.mean([s['negative_log_line_mass'] for s in songs if s['variant']==variant])),
            'mean_silver_coverage':float(np.mean([s['metrics']['correct_line_coverage'] for s in songs if s['variant']==variant]))} for variant in variants],
            key=lambda row:(row['mean_per_song_sung_line_nll'],row['variant']))
        receipt.update(mode='Actual receivedPCM SOFA independent validation, MODEL timing labels only',
            reference_role='MODEL-generated CTM only, no human annotation input',selected=ranking[0]['variant'],ranking=ranking,
            selection_rule='Minimum equal-artist mean sung-line NLL,1e-12floor; lexical tie',quality_limit='Silver validation is not true lyric accuracy')
        print(json.dumps({'selected':receipt['selected'],'ranking':ranking}),flush=True)
    atomic_json(target,receipt)
    if not args.human_regression: (args.input/'selection-source.py').write_bytes(Path(__file__).read_bytes())


if __name__=='__main__': main()
