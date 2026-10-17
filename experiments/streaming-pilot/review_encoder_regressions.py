"""Compare the two full-encoder initializations on five frozen regressions.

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
    training=json.loads(args.training_control.read_text());names=('scratch-selected','pretrained-selected')
    if training['final_rng_equality']!={key:True for key in ('rng','noise_rng','torch_rng','cuda_rng')}:
        raise ValueError('Unmatched full-fit sampling trajectories')
    if {row['initialization']:row['steps'] for row in training['optimizer_step_counters']}!={'scratch':[2000],'pretrained':[2000]}:
        raise ValueError('Both full fits must actually complete2000optimizer updates')
    for name in names:
        state=json.loads((args.batch/name/'batch.json').read_text())
        if state['status']!='complete':raise ValueError('Both received batches must complete before comparison')
        if state['contract']['inputs_sha256']!=sha256(args.inputs/'manifest.json'):raise ValueError('Regression preparation changed')
        batch.append(state)
    songs=[]
    for row in inputs['songs']:
        runs=[];arms=[]
        for name in names:
            directory=args.batch/name/row['id'];run=json.loads((directory/'run.json').read_text())
            score=json.loads((directory/'evaluation.json').read_text());runs.append(run)
            export=json.loads(Path(run['checkpoint_source']).with_suffix('.json').read_text())
            if (run['audio_sha256']!=row['prepared_audio_sha256'] or run['lyrics_sha256']!=row['lyrics_sha256']
                    or export['output_sha256']!=run['checkpoint_sha256']
                    or export['source_step']!=run['checkpoint_step']):raise ValueError('Frozen input/training checkpoint binding differs')
            arms.append({'arm':name,'run_sha256':sha256(directory/'run.json'),'events_sha256':sha256(directory/'events.jsonl'),
                'evaluation_sha256':sha256(directory/'evaluation.json'),'readiness_seconds':run['readiness_seconds'],
                'metrics':{key:score[key] for key in ('correct_line_coverage','display_precision','unacquired_lines','sung_abstention_rate',
                    'predicted_nonsung_seconds','incorrect_jumps','backward_jumps','real_time_factor','end_to_end_seconds',
                    'queue_seconds','stable_acquisition_delay_seconds')},
                'fixed_selectivity':evaluate_run(directory,Path(row['audio_source']).with_name('reference.json'),'conditional_line_mass')})
        for key in ('audio_sha256','lyrics_sha256','statistics_sha256','pronunciation_sha256','source_sha256','tracker_config','device'):
            if runs[0][key]!=runs[1][key]:raise ValueError('Unmatched runtime/input condition: '+key)
        first=dict(runs[0]['training_contract']);second=dict(runs[1]['training_contract'])
        if (first.pop('initialization'),second.pop('initialization'))!=('scratch','pretrained'):raise ValueError('Wrong initialization arms')
        first.pop('initialization_scope');second.pop('initialization_scope')
        if first!=second or first['steps']!=2000:raise ValueError('Full encoder contracts differ beyond initialization')
        if any(run['checkpoint_materialization']['mode']!='hardlink' for run in runs):raise ValueError('Different checkpoint load policies')
        songs.append({'id':row['id'],'same_input_runtime_config':True,'arms':arms})
    baseline=json.loads(args.baseline.read_text())
    report={'schema':1,'recorded_at':utc_now(),'meaning':'paired full-encoder initialization comparison, same2000update training budget/dev selector, five exposed received regressions',
        'source_sha256':sha256(Path(__file__)),'input_manifest_sha256':sha256(args.inputs/'manifest.json'),
        'batch_sha256':{name:sha256(args.batch/name/'batch.json') for name in names},
        'training_control_sha256':sha256(args.training_control),'baseline_receipt_sha256':sha256(args.baseline),
        'songs':songs,'older_baseline':baseline['songs'],
        'limits':'all references previously exposed; scratch selected1900/pretrained selected2000by identical fixed development-loss criterion after both2000update fits; no threshold/checkpoint selected here; six fixed confidence filters retain original availability clocks, filter cost unmeasured; model readiness excludes Python module imports/browser/capture; concurrent local load and tracker decisions affect measured runtime, not a causal speed claim; older baseline model/grid/PCM preparation/startup differ; neither initialization presumed best and no convergence/data-size claim'}
    atomic_json(args.output,report)
    print(json.dumps([{ 'id':s['id'],'arms':[{'arm':a['arm'],**{k:a['metrics'][k] for k in ('correct_line_coverage','display_precision','unacquired_lines')}} for a in s['arms']]} for s in songs]),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('batch','inputs','baseline','training-control','output'):parser.add_argument('--'+name,type=Path,required=True)
    review(parser.parse_args())
