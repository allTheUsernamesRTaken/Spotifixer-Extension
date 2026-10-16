"""Block-size readiness/parity contracts on received PCM, without references."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np
from prepare_muljam import HERE,ROOT,atomic_json,sha256
from bottleneck import Bottleneck
sys.path.insert(0,str(HERE.parent/'online-ctc'))
from acoustic import received_packets
from recovery import process_lock


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'results/acoustic-cadence-v1')
    parser.add_argument('--deadline',type=float,required=True)
    args=parser.parse_args()
    output=args.output.resolve(); output.mkdir(parents=True,exist_ok=False)
    source=output/'source'; source.mkdir()
    for name in ('verify_acoustic_cadence.py','bottleneck.py','launch_bottleneck.sh','launch_xent_phone.sh','mfcc-deterministic.conf','dense-cadence-amendment-v1.json'):
        shutil.copyfile(HERE/name,source/name)
    fixture=ROOT/'local_sync/.state/qa-1792124703184/jobs/645a5ebc4ba3c76e89c2290f/audio.wav'
    packets=[]
    for endpoint,pcm,_ in received_packets(fixture,.24):
        if endpoint>12: break
        packets.append((endpoint,pcm))
    receipts=[]
    for kind,model,pdf_map in [('bottleneck',HERE/'results/muljam-cohort-v1/features/original-bottleneck.raw',None),
                               ('xent_phone',HERE/'results/xent-phone-v1/xent.raw',HERE/'results/xent-phone-v1/pdf-map.txt')]:
        runs=[]
        for frames,changed in ((60,False),(24,False),(24,True)):
            pieces,prefix,ages,service=[],[],[],[]
            with Bottleneck(model,output/f'{kind}-{frames}-{int(changed)}.log',args.deadline,pdf_map=pdf_map,frames=frames) as worker:
                for endpoint,pcm in packets:
                    values,header=worker.push(np.zeros_like(pcm) if changed and endpoint>7.2+1e-8 else pcm)
                    pieces.append(values); service.append(header['measured_roundtrip_seconds'])
                    if worker.frames: ages.append(endpoint-(worker.frames-1)*.03)
                    if endpoint<=7.2+1e-8: prefix.append(values)
                worker.push(np.empty(0,dtype=np.float32),finish=True)
            values=np.concatenate(pieces); before=np.concatenate(prefix)
            np.savez_compressed(output/f'{kind}-{frames}-{int(changed)}.npz',values=values,prefix=before)
            runs.append({'frames_per_chunk':frames,'future_changed':changed,'frames_emitted':len(values),
                         'prefix_sha256':hashlib.sha256(before.tobytes()).hexdigest(),'all_sha256':hashlib.sha256(values.tobytes()).hexdigest(),
                         'feature_age_p50':float(np.quantile(ages,.5)),'feature_age_p95':float(np.quantile(ages,.95)),
                         'p95_roundtrip_seconds':float(np.quantile(service,.95)),'total_service_seconds':sum(service)})
        with np.load(output/f'{kind}-60-0.npz') as a,np.load(output/f'{kind}-24-0.npz') as b:
            common=min(len(a['values']),len(b['values']))
            maximum=float(np.max(np.abs(a['values'][:common]-b['values'][:common])))
        if maximum>1e-3 or runs[1]['prefix_sha256']!=runs[2]['prefix_sha256'] or runs[1]['all_sha256']==runs[2]['all_sha256']:
            raise ValueError('Cadence value parity or future invariance/sensitivity failed')
        if runs[1]['feature_age_p95']>=runs[0]['feature_age_p95']:
            raise ValueError('Smaller block did not improve actual readiness')
        receipts.append({'kind':kind,'model_sha256':sha256(model),'common_frames_compared':common,
                         'max_absolute_output_error':maximum,'runs':runs,'passed':True})
    receipt={'passed':True,'mode':'actual received16kmono saved tabcapture fixture, no human references',
             'checks':receipts,'source_sha256':{path.name:sha256(path) for path in source.iterdir()},'deadline_epoch':args.deadline}
    atomic_json(output/'receipt.json',receipt)
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    with process_lock(HERE.parent/'cached-alignment/results/legacy.lock'): main()
