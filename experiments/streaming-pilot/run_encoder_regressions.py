"""Serial full-encoder comparison over the five frozen exposed regressions.

Each received replay uses a new CPU process. Freeze the checkpoint before this
batch; reference payloads enter only the evaluator after each replay completes.
No training, threshold selection, test access or external services are involved.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import time
from data import HERE,atomic_json,sha256
from recovery import utc_now


def batch(args):
    manifest=args.inputs/'manifest.json';data=json.loads(manifest.read_text())
    if data['status']!='complete' or data['role']!='previously exposed regression only':raise ValueError('Require frozen exposed regression inputs')
    contract={'checkpoint_sha256':sha256(args.checkpoint),'inputs_sha256':sha256(manifest),
        'statistics_sha256':sha256(args.statistics),'source_sha256':sha256(Path(__file__)),
        'runtime_source_sha256':{name:sha256(HERE/name) for name in ('replay_emformer_phone.py','emformer_phone.py','emformer_model.py',
            'phone_alignment.py','nus48e.py','model.py','data.py')},
        'evaluation_source_sha256':sha256(HERE.parent/'streaming-alignment/evaluate.py'),
        'song_ids':[row['id'] for row in data['songs']],'device':'cpu','mode':'native40ms full-encoder dense HMM, unchanged display/recovery configuration',
        'checkpoint_materialization':'hardlink of receipt-verified frozen inference export; same policy in both encoder arms'}
    args.output.mkdir(parents=True,exist_ok=True);runpath=args.output/'batch.json'
    if runpath.exists():
        run=json.loads(runpath.read_text())
        if run['contract']!=contract:raise ValueError('Changed regression batch contract')
        if run['status']=='complete':raise FileExistsError('Completed batch immutable')
    else:run={'schema':1,'status':'preparing','started_at':utc_now(),'contract':contract,'results':[]}
    run.update(status='running');atomic_json(runpath,run)
    for row in data['songs']:
        if time()>=args.deadline:run.update(status='checkpointed_deadline');break
        if shutil.disk_usage(args.output).free<5*1024**3:run.update(status='checkpointed_storage');break
        audio=args.inputs/row['id']/'audio.wav';lyrics=audio.with_name('lyrics.txt');output=args.output/row['id']
        if sha256(audio)!=row['prepared_audio_sha256'] or sha256(lyrics)!=row['lyrics_sha256']:raise ValueError('Frozen recording/lyrics changed')
        if sha256(args.checkpoint)!=contract['checkpoint_sha256']:raise ValueError('Checkpoint changed during batch')
        if (output/'run.json').exists():
            previous=json.loads((output/'run.json').read_text())
            if (previous['status']!='complete' or previous.get('architecture')!='emformer_dense_phone' or previous['checkpoint_sha256']!=contract['checkpoint_sha256']
                    or previous['audio_sha256']!=row['prepared_audio_sha256'] or previous['lyrics_sha256']!=row['lyrics_sha256']):
                raise ValueError('Preserve incomplete/mismatched replay for inspection: '+str(output))
        else:
            subprocess.run([sys.executable,'-X','utf8',str(HERE/'replay_emformer_phone.py'),'--audio',str(audio),'--lyrics',str(lyrics),
                '--checkpoint',str(args.checkpoint),'--statistics',str(args.statistics),'--output',str(output),
                '--checkpoint-materialization','hardlink','--save-emissions','--deadline',str(args.deadline)],check=True)
        # The reference path comes from frozen metadata; its contents were never
        # read by the model process or any checkpoint selection in this batch.
        if not (output/'evaluation.json').exists():
            references=Path(row['audio_source']).with_name('reference.json')
            subprocess.run([sys.executable,'-X','utf8',str(HERE.parent/'streaming-alignment/evaluate.py'),
                '--output',str(output),'--references',str(references)],check=True)
        score=json.loads((output/'evaluation.json').read_text())
        if score['status']!='complete':raise ValueError('Incomplete received score')
        record={'id':row['id'],'run_sha256':sha256(output/'run.json'),'events_sha256':sha256(output/'events.jsonl'),
            'evaluation_sha256':sha256(output/'evaluation.json'),'metrics':{key:score[key] for key in (
                'correct_line_coverage','display_precision','unacquired_lines','sung_abstention_rate',
                'predicted_nonsung_seconds','real_time_factor','queue_seconds','stable_acquisition_delay_seconds')}}
        run['results']=[old for old in run['results'] if old['id']!=row['id']]+[record];atomic_json(runpath,run)
    if len(run['results'])==len(data['songs']):run.update(status='complete',finished_at=utc_now())
    atomic_json(runpath,run);print(json.dumps({'status':run['status'],'results':run['results']}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','statistics','inputs','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--deadline',type=float,required=True);batch(parser.parse_args())
