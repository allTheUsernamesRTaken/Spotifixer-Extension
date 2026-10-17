"""Freeze matched tracking controls, retaining any slower actual replay separately."""
import argparse
import json
from pathlib import Path
import numpy as np
from data import atomic_json,sha256
from recovery import utc_now


METRICS=('correct_line_coverage','display_precision','sung_abstention_rate','unacquired_lines',
    'predicted_nonsung_seconds','stable_acquisition_delay_seconds','incorrect_jumps',
    'end_to_end_seconds','queue_seconds','real_time_factor')
ARRAYS=('log_probs','voice','times','onset_probability','packet_frame_ends')


def summary(directory):
    run=json.loads((directory/'run.json').read_text());score=json.loads((directory/'evaluation.json').read_text())
    if run['status']!='complete' or score['status']!='complete':raise ValueError('Only frozen completed replays')
    events=[json.loads(line) for line in (directory/'events.jsonl').read_text().splitlines()]
    return run,{'directory':str(directory),'run_sha256':sha256(directory/'run.json'),
        'events_sha256':sha256(directory/'events.jsonl'),'evaluation_sha256':sha256(directory/'evaluation.json'),
        'checkpoint_sha256':run['checkpoint_sha256'],'readiness_seconds':run['readiness_seconds'],
        'maximum_best_line':max(row['best_line'] for row in events),'recovery_changes':sum(row.get('recovered',False) for row in events),
        'metrics':{key:score[key] for key in METRICS}}


def compare(learned,fixed,slow,output):
    if output.exists():raise FileExistsError('Preserve frozen comparison')
    runs=[];arms=[]
    for directory in (learned,fixed):
        run,arm=summary(directory);runs.append(run);arms.append(arm)
    equal_keys=('checkpoint_sha256','audio_sha256','lyrics_sha256','statistics_sha256','pronunciation_sha256','source_sha256','tracker_config')
    if not all(runs[0][key]==runs[1][key] for key in equal_keys):raise ValueError('Unmatched model/input/config/source')
    if [run['onset_hmm_mode'] for run in runs]!=['learned','fixed']:raise ValueError('Expected learned/fixed arms')
    with np.load(learned/'emissions.npz') as a,np.load(fixed/'emissions.npz') as b:
        equal={key:bool(np.array_equal(a[key],b[key])) for key in ARRAYS}
    if not all(equal.values()):raise ValueError('Acoustic/clock grid changed between tracking arms')
    report={'schema':1,'recorded_at':utc_now(),'meaning':'same-checkpoint received tracking control on already exposed regression',
        'equal_shared_model_input_source_config':True,'all_acoustic_onset_and_frame_arrays_bit_equal':equal,'arms':arms,
        'source_sha256':sha256(Path(__file__)),
        'limits':'actual availability includes measured startup/queue; runtime load is not controlled by model identity; no reference-based tuning or untouched-test claim'}
    if slow:
        run,arm=summary(slow)
        if not all(run[key]==runs[0][key] for key in equal_keys):raise ValueError('Slow replay differs in model/input/source')
        with np.load(learned/'emissions.npz') as a,np.load(slow/'emissions.npz') as b:
            arm['acoustic_arrays_bit_equal_to_repeated_arm']={key:bool(np.array_equal(a[key],b[key])) for key in ARRAYS}
        report['preserved_slow_actual_replay']=arm
        report['runtime_note']='Slow replay retained, repeat prompted by observed backlog/startup anomaly; cause unestablished. Both measured availability outcomes reported.'
    atomic_json(output,report);return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('learned','fixed','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--slow',type=Path);args=parser.parse_args()
    report=compare(args.learned,args.fixed,args.slow,args.output)
    print(json.dumps({'equal_inputs':report['all_acoustic_onset_and_frame_arrays_bit_equal'],
        'metrics':[arm['metrics'] for arm in report['arms']]}),flush=True)
