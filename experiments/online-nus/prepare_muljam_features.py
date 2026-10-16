"""Resumable training-only original NUS features; no evaluation annotation input."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter, time
import numpy as np

from prepare_muljam import HERE, ROOT, MAX_OUTPUT_BYTES, atomic_json, sha256
from fit_transitions import linux
from train_phone_head import read_matrices
sys.path.insert(0,str(HERE.parent/'streaming-alignment'))
from recovery import process_lock


def run(args):
    output = args.cohort.resolve()
    plan_path = output/'selection.json'
    plan = json.loads(plan_path.read_text())
    receipts = json.loads((output/'mirror/audio-receipts.json').read_text())
    if receipts.get('status') != 'complete' or receipts['selection_sha256'] != sha256(plan_path):
        raise ValueError('Complete fixed cohort is required')
    features = output/'features'
    features.mkdir(exist_ok=True)
    model = ROOT/'experiments/lyrics-alignment/.tools/vendor/NUSAutoLyrixAlign/exp_asru_PHON/chain/cnn-tdnn_sp/final.mdl'
    image = model.parents[3]/'kaldi.simg'
    raw = features/'original-bottleneck.raw'
    if not raw.exists():
        command = ['wsl','-d','Ubuntu-24.04','--','timeout','180','singularity','exec','--bind','/mnt/c:/mnt/c',linux(image),
                   linux(HERE/'.build/export-bottleneck-v1'),linux(model),linux(raw)]
        subprocess.run(command,check=True)
        atomic_json(features/'model.json',{'source_model_sha256':sha256(model),'raw_sha256':sha256(raw),'binary_sha256':sha256(HERE/'.build/export-bottleneck-v1')})
    else:
        meta = json.loads((features/'model.json').read_text())
        if meta['raw_sha256'] != sha256(raw) or meta['source_model_sha256'] != sha256(model):
            raise ValueError('Original feature model changed')
    classes = {name:i for i,name in enumerate(plan['classes'])}
    manifest_path = features/'manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
        'schema':1,'status':'running','selection_sha256':sha256(plan_path),'plan_commit':'9370a57',
        'supervision':'training-only weak MulJam line sequences; no human references',
        'feature_model_sha256':sha256(raw),'source_sha256':sha256(__file__),'batches':{},'songs':{},'deadline_epoch':args.deadline}
    current_config = sha256(HERE/'mfcc-deterministic.conf')
    if manifest.get('mfcc_config_sha256',current_config) != current_config or manifest['source_sha256'] != sha256(__file__):
        raise ValueError('Do not mix feature preprocessing revisions in one cohort')
    manifest['mfcc_config_sha256'] = current_config
    manifest['mfcc_intermediate_compressed'] = False
    shutil.copyfile(HERE/'mfcc-deterministic.conf',features/'mfcc-deterministic.conf')
    if manifest['selection_sha256'] != sha256(plan_path):
        raise ValueError('Selection changed')
    total_started = perf_counter()
    for batch_number, first in enumerate(range(0,len(plan['songs']),8)):
        if time() >= args.deadline or shutil.disk_usage(output).free < 3*1024**3:
            raise TimeoutError('Work deadline/free-space guard')
        key = f'{batch_number:02}'
        songs = plan['songs'][first:first+8]
        if key in manifest['batches'] and manifest['batches'][key].get('status') == 'complete':
            if all(sha256(features/manifest['songs'][row['id']]['file']) == manifest['songs'][row['id']]['sha256'] for row in songs):
                continue
            raise ValueError('Previously completed feature batch changed')
        attempts = [path for path in features.glob(f'batch-{key}-attempt-*') if path.is_dir()]
        directory = features/f'batch-{key}-attempt-{len(attempts)+1}'
        directory.mkdir()
        rows = []
        for row in songs:
            wav = output/'audio'/row['id']/'audio.wav'
            if sha256(wav) != receipts['songs'][row['id']]['wav_sha256']:
                raise ValueError('Downloaded training audio changed')
            rows.append(row['id']+' '+linux(wav))
        (directory/'wav.scp').write_text('\n'.join(rows)+'\n',encoding='utf-8',newline='\n')
        shutil.copyfile(HERE/'muljam_features.sh',directory/'source.sh')
        remaining = min(900,int(args.deadline-time()))
        command = ['wsl','-d','Ubuntu-24.04','--','timeout','--signal=TERM','--kill-after=10s',str(remaining),
                   'bash',linux(directory/'source.sh'),linux(ROOT),linux(directory),linux(raw)]
        manifest['batches'][key] = {'status':'running','directory':directory.name,'command':command}
        atomic_json(manifest_path,manifest)
        tick = perf_counter()
        with (directory/'worker.log').open('w',encoding='utf-8') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=remaining+20)
        matrices = read_matrices(directory/'bottleneck.ark')
        if set(matrices) != {row['id'] for row in songs}:
            raise ValueError('Missing or extra feature utterance')
        for row in songs:
            matrix = matrices[row['id']]
            decoded_duration = receipts['songs'][row['id']]['decoded_duration']
            if matrix.shape[1] != 256 or abs(len(matrix)*.03-decoded_duration) > .1:
                raise ValueError('Feature clock/dimension mismatch')
            arrays, metadata, quantization = {}, [], 0.
            for number,crop in enumerate(row['crops']):
                start,end = math.ceil(crop['start']/.03), min(len(matrix),math.ceil(crop['end']/.03))
                left = max(0,start-28)  # All actual causal TCN left context.
                selected = matrix[left:end]
                values = selected.astype(np.float16)
                quantization = max(quantization,float(np.max(np.abs(values.astype(np.float32)-selected))))
                if not np.isfinite(values).all():
                    raise ValueError('Feature float16 overflow')
                target = [classes[name] for name in crop['phones']]
                if end-start < len(target)+sum(a==b for a,b in zip(target,target[1:])):
                    raise ValueError('Fixed crop lacks enough valid CTC frames')
                arrays[f'x{number:04}'] = values
                metadata.append({'key':f'x{number:04}','loss_offset':start-left,'target':target,'line':crop['line'],
                                 'source_start_frame':left,'source_end_frame':end})
            npz = directory/(row['id']+'.npz')
            np.savez_compressed(npz,**arrays)
            atomic_json(directory/(row['id']+'.json'),metadata)
            # Training-only sufficient statistics include full training tracks;
            # validation tracks never affect feature standardization.
            if row['split'] == 'train':
                np.savez(directory/(row['id']+'-stats.npz'),count=len(matrix),total=matrix.sum(axis=0,dtype=np.float64),squared=np.square(matrix.astype(np.float64)).sum(axis=0))
            manifest['songs'][row['id']] = {'split':row['split'],'artist_id':row['artist_id'],
                'file':str(npz.relative_to(features)),'sha256':sha256(npz),'crop_metadata_sha256':sha256(npz.with_suffix('.json')),
                'frames':len(matrix),'crops':len(metadata),'float16_max_absolute_error':quantization}
        manifest['batches'][key].update(status='complete',wall_seconds=perf_counter()-tick,feature_ark_sha256=sha256(directory/'bottleneck.ark'))
        atomic_json(manifest_path,manifest)
        disk_bytes = sum(path.stat().st_size for path in output.rglob('*') if path.is_file())
        print(json.dumps({'feature_batch':key,'completed_songs':len(manifest['songs']),'batch_seconds':perf_counter()-tick,'cohort_bytes':disk_bytes}),flush=True)
        if disk_bytes > MAX_OUTPUT_BYTES:
            raise ValueError('Two GiB iteration output cap reached; preserve outputs')
    counts = Counter(row['split'] for row in manifest['songs'].values())
    if dict(counts) != plan['counts']:
        raise ValueError('Feature cohort differs from fixed selection')
    # Interrupted attempts must not enter statistics twice. Use manifest-owned
    # completed paths only rather than every file found in results.
    count,total,squared = 0,np.zeros(256,dtype=np.float64),np.zeros(256,dtype=np.float64)
    for row in manifest['songs'].values():
        if row['split'] == 'train':
            path = features/row['file']
            with np.load(path.with_name(path.stem+'-stats.npz')) as values:
                count += int(values['count']); total += values['total']; squared += values['squared']
    mean = total/count
    scale = np.sqrt(np.maximum(squared/count-mean**2,1e-10))
    np.savez(features/'standardization.npz',mean=mean,scale=scale,training_frames=count)
    manifest.update(status='complete',this_invocation_seconds=perf_counter()-total_started,training_frames=count,
                    standardization_sha256=sha256(features/'standardization.npz'),counts=dict(counts))
    atomic_json(manifest_path,manifest)
    print(json.dumps({'status':'complete','counts':dict(counts),'training_frames':count}),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort',type=Path,default=HERE/'results/muljam-cohort-v1')
    parser.add_argument('--deadline',type=float,required=True)
    args = parser.parse_args()
    with process_lock(HERE.parent/'cached-alignment/results/legacy.lock'):
        run(args)
