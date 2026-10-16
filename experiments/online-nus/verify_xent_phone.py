"""Exact model export, independent aggregation and received-prefix contracts."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import numpy as np
from prepare_muljam import HERE,ROOT,atomic_json,sha256
from fit_transitions import linux
from bottleneck import Bottleneck
sys.path.insert(0,str(HERE.parent/'online-ctc'))
from acoustic import received_packets
from recovery import process_lock


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'results/xent-phone-v1')
    parser.add_argument('--deadline',type=float,required=True)
    args=parser.parse_args()
    output=args.output.resolve(); output.mkdir(parents=True,exist_ok=False)
    vendor=ROOT/'experiments/lyrics-alignment/.tools/vendor/NUSAutoLyrixAlign'
    model=vendor/'exp_asru_PHON/chain/cnn-tdnn_sp/final.mdl'
    phones=vendor/'data/lang_asru_PHON_final_mirex/phones.txt'
    source=output/'source'; source.mkdir()
    for name in ('export_xent_phone.cc','stream_bottleneck.cc','launch_xent_phone.sh','bottleneck.py','verify_xent_phone.py','xent-phone-plan-v1.json','mfcc-deterministic.conf'):
        shutil.copyfile(HERE/name,source/name)
    command=['wsl','-d','Ubuntu-24.04','--','timeout','180','singularity','exec','--bind','/mnt/c:/mnt/c',linux(vendor/'kaldi.simg'),
             linux(HERE/'.build/export-xent-phone-v1'),linux(model),linux(phones),linux(output)]
    with (output/'export.log').open('w') as log: subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    mapping=np.loadtxt(output/'pdf-map.txt',dtype=np.int64)
    labels=json.loads((output/'mapping.json').read_text())
    assert mapping.shape==(5448,) and labels['exact_pretrained_parameters'] and labels['classes'][0]=='BACKGROUND'
    assert np.array_equal(np.bincount(mapping,minlength=40),labels['pdf_class_counts'])
    fixture=ROOT/'local_sync/.state/qa-1792124703184/jobs/645a5ebc4ba3c76e89c2290f/audio.wav'
    packets=[]
    for endpoint,pcm,_ in received_packets(fixture,.24):
        if endpoint>12: break
        packets.append((endpoint,pcm))
    traces=[]
    for changed in (False,True):
        probe=output/'pdf-probe.bin' if not changed else None
        blocks,prefix,updates=[],[],[]
        with Bottleneck(output/'xent.raw',output/f'worker-{int(changed)}.log',args.deadline,pdf_map=output/'pdf-map.txt',probe=probe) as worker:
            for endpoint,pcm in packets:
                values,header=worker.push(np.zeros_like(pcm) if changed and endpoint>7.2+1e-8 else pcm)
                blocks.append(values); updates.append(header)
                if endpoint<=7.2+1e-8: prefix.append(values)
            worker.push(np.empty(0,dtype=np.float32),finish=True)
        values=np.concatenate(blocks); before=np.concatenate(prefix)
        np.savez_compressed(output/f'probabilities-{int(changed)}.npz',log_probs=values,prefix=before)
        if len(values) and np.max(np.abs(np.logaddexp.reduce(values,axis=1)))>1e-4:
            raise ValueError('Aggregated output is not normalized')
        traces.append({'prefix_sha256':hashlib.sha256(before.tobytes()).hexdigest(),'all_sha256':hashlib.sha256(values.tobytes()).hexdigest(),
                       'prefix_frames':len(before),'p95_roundtrip_seconds':float(np.quantile([x['measured_roundtrip_seconds'] for x in updates],.95))})
    if traces[0]['prefix_sha256']!=traces[1]['prefix_sha256'] or traces[0]['all_sha256']==traces[1]['all_sha256']:
        raise ValueError('Received-prefix future invariance/sensitivity failed')
    data=(output/'pdf-probe.bin').read_bytes()
    raw_dims,classes=struct.unpack_from('<ii',data)
    if (raw_dims,classes)!=(5448,40) or (len(data)-8)%(4+4*(raw_dims+classes)):
        raise ValueError('Malformed actual model probe')
    row_bytes=4+4*(raw_dims+classes)
    count=(len(data)-8)//row_bytes
    if count!=100: raise ValueError('Expected100independent probe frames')
    maximum,normalization=0.,0.
    for index in range(count):
        offset=8+index*row_bytes
        if struct.unpack_from('<i',data,offset)[0]!=index: raise ValueError('Probe frame order changed')
        pdfs=np.frombuffer(data,dtype='<f4',count=5448,offset=offset+4).astype(np.float64)
        actual=np.frombuffer(data,dtype='<f4',count=40,offset=offset+4+5448*4)
        expected=np.asarray([np.logaddexp.reduce(pdfs[mapping==label]) for label in range(40)])
        maximum=max(maximum,float(np.max(np.abs(actual-expected))))
        normalization=max(normalization,abs(float(np.logaddexp.reduce(pdfs))))
    if maximum>1e-5 or normalization>1e-4: raise ValueError('Independent exact aggregation check failed')
    receipt={'passed':True,'plan_commit':'edc23a6','mode':'existing pretrained xent, exact40phone aggregation, no fitting/references',
             'mapping':labels,'independent_probe_frames':count,'maximum_group_logprob_error':maximum,'maximum_pdf_log_normalization_error':normalization,
             'traces':traces,'source_model_sha256':sha256(model),'phones_sha256':sha256(phones),'raw_sha256':sha256(output/'xent.raw'),
             'map_sha256':sha256(output/'pdf-map.txt'),'source_sha256':{path.name:sha256(path) for path in source.iterdir()},
             'binary_sha256':sha256(HERE/'.build/stream-emissions-v1'),'deadline_epoch':args.deadline,'human_labels_read':False}
    atomic_json(output/'receipt.json',receipt)
    print(json.dumps({k:receipt[k] for k in ('passed','maximum_group_logprob_error','maximum_pdf_log_normalization_error','traces')}),flush=True)


if __name__=='__main__':
    with process_lock(HERE.parent/'cached-alignment/results/legacy.lock'): main()
