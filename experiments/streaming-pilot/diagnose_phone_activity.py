"""Analyze frozen received emissions using exposed regression references only.

No training labels are emitted. Reference timing enters after replay freezes.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from data import atomic_json,sha256


def diagnose(replays,reference,output):
    if output.exists():raise FileExistsError('Preserve frozen diagnostics')
    refs=json.loads(reference.read_text(encoding='utf-8'))
    report={'meaning':'exposed regression activity diagnosis, not training labels or untouched test',
        'reference_sha256':sha256(reference),'source_sha256':sha256(Path(__file__)),'models':[]}
    for root in replays:
        run=json.loads((root/'run.json').read_text());assert run['status']=='complete'
        if sha256(root/'emissions.npz')!=run['emissions_sha256']:raise ValueError('Changed frozen emissions')
        with np.load(root/'emissions.npz',allow_pickle=False) as saved:
            times=saved['times'];voice=saved['voice'];lp=saved['log_probs'].astype(np.float64)
        posterior=lp-np.log(run['training_contract']['class_weights'])
        posterior-=np.logaddexp.reduce(posterior,axis=1,keepdims=True)
        sung=np.zeros(len(times),dtype=bool)
        for row in refs:sung|=(times>=row['start'])&(times<row['end'])
        stats={}
        for subset,mask in (('reference_sung',sung),('reference_gap',~sung)):
            stats[subset]={'frames':int(mask.sum()),'voice_head_mean':float(voice[mask].mean()),
                'voice_head_fraction_above_.6':float((voice[mask]>=.6).mean()),
                'dense_silence_mean':float(np.exp(posterior[mask,0]).mean()),
                'non_silence_argmax_fraction':float((posterior[mask].argmax(1)!=0).mean())}
        report['models'].append({'directory':str(root.resolve()),'run_sha256':sha256(root/'run.json'),
            'emissions_sha256':sha256(root/'emissions.npz'),'stats':stats})
    atomic_json(output,report);print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--replays',nargs='+',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();diagnose(args.replays,args.reference,args.output)
