"""Actual received-prefix feature invariance; no annotation or lyric inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import time
import numpy as np
from prepare_muljam import HERE,ROOT,atomic_json,sha256
from fit_transitions import linux
from bottleneck import Bottleneck
sys.path.insert(0,str(HERE.parent/'online-ctc'))
from acoustic import received_packets
from recovery import process_lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'results/bottleneck-contract-v1')
    parser.add_argument('--deadline',type=float,required=True)
    args = parser.parse_args()
    output = args.output.resolve(); output.mkdir(parents=True,exist_ok=False)
    vendor = ROOT/'experiments/lyrics-alignment/.tools/vendor/NUSAutoLyrixAlign'
    model = vendor/'exp_asru_PHON/chain/cnn-tdnn_sp/final.mdl'
    raw = output/'features.raw'
    subprocess.run(['wsl','-d','Ubuntu-24.04','--','timeout','180','singularity','exec','--bind','/mnt/c:/mnt/c',linux(vendor/'kaldi.simg'),
                    linux(HERE/'.build/export-bottleneck-v1'),linux(model),linux(raw)],check=True)
    for name in ('export_bottleneck.cc','stream_bottleneck.cc','launch_bottleneck.sh','bottleneck.py','verify_bottleneck.py','mfcc-deterministic.conf'):
        shutil.copyfile(HERE/name,output/name)
    audio = ROOT/'experiments/lyrics-alignment/input/jamendo/jam01/audio.wav'
    # This saved development song is only a protocol fixture. No labels read.
    packets = []
    for end,pcm,seconds in received_packets(audio,.24):
        if end>12: break
        packets.append((end,pcm))
    traces = []
    for changed in (False,True):
        prefix,full,updates = [],[],[]
        with Bottleneck(raw,output/f'worker-{int(changed)}.log',args.deadline) as worker:
            load = worker.load_seconds
            for end,pcm in packets:
                if time()>=args.deadline: raise TimeoutError('Work deadline')
                values,receipt = worker.push(np.zeros_like(pcm) if changed and end>7.2+1e-8 else pcm)
                full.append(values); updates.append(receipt)
                if end<=7.2+1e-8: prefix.append(values)
            _,flush = worker.push(np.empty(0,dtype=np.float32),finish=True)
        prefix = np.concatenate(prefix)
        full = np.concatenate(full)
        np.savez_compressed(output/f'features-{int(changed)}.npz',prefix=prefix,all=full)
        traces.append({'load_seconds':load,'prefix_sha256':hashlib.sha256(prefix.tobytes()).hexdigest(),
                       'prefix_frames':len(prefix),'full_sha256':hashlib.sha256(full.tobytes()).hexdigest(),
                       'updates':updates,'flush':flush})
    if traces[0]['prefix_sha256']!=traces[1]['prefix_sha256'] or traces[0]['full_sha256']==traces[1]['full_sha256']:
        raise ValueError('Future replacement invariance/sensitivity failed')
    if any(row['first_frame']*.03 > row['prefix_end']+1e-9 for trace in traces for row in trace['updates'] if row['frames']):
        raise ValueError('Feature time exceeds received PCM')
    result = {'passed':True,'mode':'actual packet-only CPU model; development PCM fixture; no labels',
              'source_model_sha256':sha256(model),'feature_model_sha256':sha256(raw),
              'audio_sha256':sha256(audio),'source_sha256':{path.name:sha256(path) for path in output.glob('*.py')},
              'future_replacement_after_seconds':7.2,'prefix_exactly_unchanged':True,'later_features_changed':True,
              'traces':traces,'deadline_epoch':args.deadline}
    atomic_json(output/'receipt.json',result)
    print(json.dumps({'passed':True,'prefix_frames':traces[0]['prefix_frames'],
                     'p95_roundtrip_seconds':[float(np.quantile([row['measured_roundtrip_seconds'] for row in trace['updates']],.95)) for trace in traces]}),flush=True)


if __name__ == '__main__':
    with process_lock(HERE.parent/'cached-alignment/results/legacy.lock'):
        main()
