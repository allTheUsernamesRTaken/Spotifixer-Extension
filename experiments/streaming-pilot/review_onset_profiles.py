"""Compare frozen five-song tracking and all predefined selectivity points.

Conditional graph mass is not calibrated confidence. Select no deployment point;
preserve actual availability, including cold startup and any measured backlog.
"""
import argparse
import json
from pathlib import Path
from data import atomic_json,sha256
from evaluate_selectivity import evaluate_run
from recovery import utc_now


def review(args):
    if args.output.exists():raise FileExistsError('Preserve frozen review')
    inputs=json.loads((args.inputs/'manifest.json').read_text());batch=[]
    training=json.loads(args.training_control.read_text())
    for name in ('original','hard'):
        state=json.loads((args.batch/name/'batch.json').read_text())
        if state['status']!='complete':raise ValueError('Both received batches must complete before comparison')
        if state['contract']['inputs_sha256']!=sha256(args.inputs/'manifest.json'):raise ValueError('Regression preparation changed')
        batch.append(state)
    songs=[]
    for row in inputs['songs']:
        runs=[];arms=[]
        for name in ('original','hard'):
            directory=args.batch/name/row['id'];run=json.loads((directory/'run.json').read_text())
            score=json.loads((directory/'evaluation.json').read_text());runs.append(run)
            export=json.loads(Path(run['checkpoint_source']).with_suffix('.json').read_text())
            if (run['audio_sha256']!=row['prepared_audio_sha256'] or run['lyrics_sha256']!=row['lyrics_sha256']
                    or export['output_sha256']!=run['checkpoint_sha256']
                    or export['source_checkpoint_sha256']!=training[name]['checkpoint_sha256']):raise ValueError('Frozen input/training checkpoint binding differs')
            arms.append({'arm':name,'run_sha256':sha256(directory/'run.json'),'events_sha256':sha256(directory/'events.jsonl'),
                'evaluation_sha256':sha256(directory/'evaluation.json'),'readiness_seconds':run['readiness_seconds'],
                'metrics':{key:score[key] for key in ('correct_line_coverage','display_precision','unacquired_lines','sung_abstention_rate',
                    'predicted_nonsung_seconds','incorrect_jumps','backward_jumps','real_time_factor','end_to_end_seconds',
                    'queue_seconds','stable_acquisition_delay_seconds')},
                'fixed_selectivity':evaluate_run(directory,Path(row['audio_source']).with_name('reference.json'),'conditional_line_mass')})
        for key in ('audio_sha256','lyrics_sha256','statistics_sha256','pronunciation_sha256','source_sha256','tracker_config','device'):
            if runs[0][key]!=runs[1][key]:raise ValueError('Unmatched runtime/input condition: '+key)
        songs.append({'id':row['id'],'same_input_runtime_config':True,'arms':arms})
    baseline=json.loads(args.baseline.read_text())
    report={'schema':1,'recorded_at':utc_now(),'meaning':'matched1000update accompaniment-strength comparison on five exposed received regressions',
        'source_sha256':sha256(Path(__file__)),'input_manifest_sha256':sha256(args.inputs/'manifest.json'),
        'batch_sha256':{name:sha256(args.batch/name/'batch.json') for name in ('original','hard')},
        'training_control_sha256':sha256(args.training_control),'baseline_receipt_sha256':sha256(args.baseline),
        'songs':songs,'older_baseline':baseline['songs'],
        'limits':'all references previously exposed; no threshold or checkpoint selected using these scores; six frozen confidence filters only remove existing displays with original clocks, filter cost unmeasured; compare precision/coverage jointly; baseline acoustic model/grid/PCM preparation/startup differ, no pure model-architecture performance claim; training changes augmentation only, not data size'}
    atomic_json(args.output,report)
    print(json.dumps([{ 'id':s['id'],'arms':[{'arm':a['arm'],**{k:a['metrics'][k] for k in ('correct_line_coverage','display_precision','unacquired_lines')}} for a in s['arms']]} for s in songs]),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('batch','inputs','baseline','training-control','output'):parser.add_argument('--'+name,type=Path,required=True)
    review(parser.parse_args())
