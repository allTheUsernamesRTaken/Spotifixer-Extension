"""Compare training/offline features with actual received-only ready frames."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter
import numpy as np
from prepare_muljam import HERE,ROOT,atomic_json,sha256
from fit_transitions import linux
from train_phone_head import read_matrices
from bottleneck import Bottleneck
sys.path.insert(0,str(HERE.parent/'online-ctc'))
from acoustic import received_packets
from recovery import process_lock


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'results/feature-parity-v1')
    parser.add_argument('--deadline',type=float,required=True)
    args=parser.parse_args()
    output=args.output.resolve(); output.mkdir(parents=True,exist_ok=False)
    fixture=ROOT/'local_sync/.state/qa-1792124703184/jobs/645a5ebc4ba3c76e89c2290f/audio.wav'
    raw=HERE/'results/bottleneck-contract-v2/features.raw'
    (output/'wav.scp').write_text('fixture '+linux(fixture)+'\n',encoding='utf-8',newline='\n')
    shutil.copyfile(HERE/'muljam_features.sh',output/'source.sh')
    command=['wsl','-d','Ubuntu-24.04','--','timeout','180','bash',linux(output/'source.sh'),linux(ROOT),linux(output),linux(raw)]
    started=perf_counter()
    with (output/'offline.log').open('w') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    offline=read_matrices(output/'bottleneck.ark')['fixture']
    received=[]
    with Bottleneck(raw,output/'online.log',args.deadline) as worker:
        for endpoint,pcm,_ in received_packets(fixture,.24):
            values,header=worker.push(pcm)
            if len(values) and abs(header['first_frame']-sum(len(part) for part in received))>0:
                raise ValueError('Received frame grid changed')
            received.append(values)
        _,flush=worker.push(np.empty(0,dtype=np.float32),finish=True)
    online=np.concatenate(received)
    error=np.abs(online-offline[:len(online)])
    np.savez_compressed(output/'comparison.npz',online=online,offline=offline,absolute_error=error)
    receipt={'passed':bool(error.max()<=1e-3),'mode':'saved actual16kmono tabcapture fixture; offline training features compared to ready-only model frames',
             'reference_labels_read':False,'frames_compared':len(online),'max_absolute_error':float(error.max()),
             'mean_absolute_error':float(error.mean()),'p50_absolute_error':float(np.quantile(error,.5)),
             'p95_absolute_error':float(np.quantile(error,.95)),'wall_seconds':perf_counter()-started,
             'fixture_sha256':sha256(fixture),'raw_model_sha256':sha256(raw),'offline_features_sha256':sha256(output/'bottleneck.ark'),
             'mfcc_config_sha256':sha256(HERE/'mfcc-deterministic.conf'),
             'flush_used_for_comparison':False,'deadline_epoch':args.deadline}
    atomic_json(output/'receipt.json',receipt)
    print(json.dumps(receipt),flush=True)
    if not receipt['passed']:
        raise ValueError(f'Training/inference feature discrepancy: {error.max()}')


if __name__=='__main__':
    with process_lock(HERE.parent/'cached-alignment/results/legacy.lock'):
        main()
