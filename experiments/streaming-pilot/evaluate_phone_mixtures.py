"""Fixed synthetic acoustic-robustness diagnostic, not first-listen lyric quality.

Original human dev phone frames plus separate dev-artist no-singing music at
declared fixed overlay profiles. Exact input hash chains permit paired model
comparison. Crop/priming evaluation is offline; real received replay is separate.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
from time import time
import numpy as np
import torch
from data import HERE,atomic_json,sha256
from incremental_model import supervised_chunk
from nus48e_corpus import NusCorpus
from phone_background import Backgrounds
from phone_model import PhoneAcoustic


def evaluate(args):
    if time()>=args.deadline:raise TimeoutError('Work-period deadline')
    args.output.mkdir(parents=True,exist_ok=False);shutil.copyfile(args.checkpoint,args.output/'checkpoint.pt')
    state=torch.load(args.output/'checkpoint.pt',map_location='cpu',weights_only=False)
    if state['contract']['architecture']!='mel_phone_frame_ce':raise ValueError('Expected own dense-phone checkpoint')
    for name in ('phone_model.py','nus48e.py','mel_model.py','incremental_model.py','model.py'):
        if state['contract']['sources'][name]!=sha256(HERE/name):raise ValueError('Acoustic implementation changed')
    torch.set_num_threads(4);model=PhoneAcoustic().eval();model.load_state_dict(state['model'])
    corpus=NusCorpus(args.corpus,args.audit);music=Backgrounds(args.backgrounds,'valid');records=corpus.fixed_validation()
    if state['contract']['prepared_manifest_sha256']!=corpus.manifest_sha256:raise ValueError('Source differs from own fit')
    weights=np.asarray(state['contract']['class_weights']);report={'schema':1,'status':'running','conditions':[],
        'meaning':'Offline primed synthetic mixture acoustic diagnosis; not lyric highlighting/live/first-listen accuracy or natural-mixture generalization',
        'checkpoint_step':state['step'],'checkpoint_sha256':sha256(args.output/'checkpoint.pt'),
        'corpus_manifest_sha256':corpus.manifest_sha256,'background_manifest_sha256':music.hash,
        'selection':'same88fixed dev crops as fit; noise RNG123percondition, distinct dev artists, no test assets',
        'source_sha256':sha256(__file__),'test_payloads_opened':False}
    for profile in (None,5.,0.,-5.):
        rng=random.Random(123);chain=hashlib.sha256();matrices={name:np.zeros((40,40),dtype=np.int64) for name in ('raw','corrected')}
        voice_false=voice_silence=0;scored=0
        for record in records:
            if time()>=args.deadline:raise TimeoutError('Work-period deadline')
            pcm,prefix,target,metadata=corpus.example(record['id'],record['first'],record['frames'])
            pcm,prefix,_=music.mix(pcm,prefix,rng,profile)
            chain.update(json.dumps(record,sort_keys=True).encode());chain.update(prefix.tobytes());chain.update(pcm.tobytes());chain.update(target.tobytes())
            with torch.inference_mode():
                logits,activity=supervised_chunk(model,torch.from_numpy(pcm)[None],torch.from_numpy(prefix)[None] if len(prefix) else None)
            if logits.shape!=(1,len(target),40):raise ValueError('Changed frame grid')
            known=target>=0
            for name,values in (('raw',logits[0].numpy()),('corrected',logits[0].numpy()-np.log(weights))):
                predicted=values.argmax(1);matrices[name]+=np.bincount(target[known]*40+predicted[known],minlength=1600).reshape(40,40)
            silence=known&(target==0);voice_silence+=int(silence.sum())
            voice_false+=int(np.sum((activity[0].sigmoid().numpy()>=.6)&silence));scored+=int(known.sum())
        metrics={}
        for name,matrix in matrices.items():
            support=matrix.sum(1);correct=matrix.diagonal();present=support>0
            metrics[name]={'known_frames':int(support.sum()),'frame_accuracy':float(correct.sum()/support.sum()),
                'voiced_phone_accuracy':float(correct[1:].sum()/max(1,support[1:].sum())),
                'macro_accuracy_supported_classes':float(np.mean(correct[present]/support[present])),
                'silence_false_phone_rate':float((support[0]-correct[0])/max(1,support[0]))}
        report['conditions'].append({'overlay_db':profile,'input_chain_sha256':chain.hexdigest(),'metrics':metrics,
            'voice_false_positive_fraction_on_manual_silence':voice_false/max(1,voice_silence),'known_frames':scored})
        atomic_json(args.output/'evaluation.json',report)
        print(json.dumps(report['conditions'][-1]),flush=True)
    report['status']='complete';atomic_json(args.output/'evaluation.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','corpus','audit','backgrounds','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--deadline',type=float,required=True);evaluate(parser.parse_args())
