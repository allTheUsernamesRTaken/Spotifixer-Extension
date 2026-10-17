"""Audit representation/quantization of original human phone-onset targets."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import time
import numpy as np
from data import HERE,atomic_json,sha256
from nus48e_corpus import NusCorpus
from nus_phone_onsets import NusPhoneOnsets


def audit(args):
    if args.output.exists():raise FileExistsError('Preserve onset source audit')
    args.output.mkdir(parents=True);corpus=NusCorpus(args.corpus,args.audit);targets=NusPhoneOnsets(corpus)
    report={'schema':1,'status':'running','manifest_sha256':corpus.manifest_sha256,'activity_audit_sha256':corpus.audit_sha256,
        'source_sha256':{name:sha256(HERE/name) for name in ('audit_nus_onsets.py','nus_phone_onsets.py','nus_phone_sequences.py','nus48e.py','nus48e_corpus.py')},
        'meaning':'original human phone-start conversion/representation audit, not new listening certification, human CTC blank labels or model predictions',
        'splits':{},'training_statistics':targets.training_statistics()}
    for split in ('train','valid'):
        accepted=original=known=positive=0;excluded=Counter();delays=[];records=[]
        for identity in corpus.splits[split]:
            if time()>=args.deadline:raise TimeoutError('Work-period deadline')
            events,mask,detail=targets.recording(identity)
            phone_count=sum(row['phone'] not in ('sil','sp') and row['end']>row['start'] for row in targets.original.intervals(identity))
            if len(detail['accepted'])+len(detail['excluded'])!=phone_count:raise ValueError('Lost original phone onset provenance')
            frames=[row['frame'] for row in detail['accepted']]
            if len(set(frames))!=len(frames) or int(events[mask].sum())!=len(frames):raise ValueError('Two original events collapsed into one frame')
            original+=phone_count;accepted+=len(frames);known+=int(mask.sum());positive+=int(events[mask].sum())
            excluded.update(row['reason'] for row in detail['excluded']);delays.extend(row['delay_seconds'] for row in detail['accepted'])
            if any(not 0<=row['delay_seconds']<=.0200000001 for row in detail['accepted']):raise ValueError('Changed causal onset grid')
            path=args.output/(identity+'.json');atomic_json(path,detail)
            records.append({'id':identity,'source_positive_phone_intervals':phone_count,'accepted_onsets':len(frames),'mapping_sha256':sha256(path)})
        report['splits'][split]={'recordings':len(records),'source_positive_phone_intervals':original,'represented_positive_onsets':positive,
            'represented_fraction':positive/original,'known_frames':known,'excluded':dict(excluded),
            'derived_center_delay_seconds':dict(zip(('p50','p95','max'),map(float,(np.median(delays),np.quantile(delays,.95),max(delays))))),
            'records':records}
    report['status']='complete';atomic_json(args.output/'audit.json',report);return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('corpus','audit','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--deadline',type=float,required=True);result=audit(parser.parse_args())
    print(json.dumps({'training_statistics':result['training_statistics'],'splits':{name:{key:value for key,value in row.items() if key!='records'} for name,row in result['splits'].items()}}),flush=True)
