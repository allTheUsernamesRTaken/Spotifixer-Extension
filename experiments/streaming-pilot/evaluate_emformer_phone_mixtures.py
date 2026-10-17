"""Paired native-grid acoustic diagnosis, separate from received highlighting.

Use an already frozen checkpoint; retain its hash and exact input hash chains.
Original human dev intervals plus dev-artist music, no test or teacher labels.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
from time import time
import numpy as np
import torch
from data import HERE,atomic_json,sha256
from nus48e_corpus import NusCorpus
from phone_background import Backgrounds
from emformer_phone import EmformerPhoneAcoustic
from emformer_phone_data import EmformerPhoneData


def evaluate(args):
    if time()>=args.deadline:raise TimeoutError('Work-period deadline')
    args.output.mkdir(parents=True,exist_ok=False);digest=sha256(args.checkpoint)
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=False,mmap=True);contract=state['contract']
    if sha256(args.checkpoint)!=digest:raise ValueError('Use a frozen checkpoint, not live latest.pt')
    if contract['architecture']!='emformer_dense_phone':raise ValueError('Expected native phone model')
    for name,value in contract['sources'].items():
        if sha256(HERE/name)!=value:raise ValueError('Training implementation changed: '+name)
    torch.set_num_threads(4);model=EmformerPhoneAcoustic(initialization='scratch').eval();model.load_state_dict(state['model'])
    corpus=NusCorpus(args.corpus,args.audit);data=EmformerPhoneData(corpus);music=Backgrounds(args.backgrounds,'valid')
    if (contract['prepared_manifest_sha256']!=corpus.manifest_sha256 or contract['activity_audit_sha256']!=corpus.audit_sha256):raise ValueError('Human source differs')
    records,rejected=data.eligible(corpus.fixed_validation());weights=np.asarray(contract['class_weights'])
    report={'schema':1,'status':'running','conditions':[],
        'meaning':'offline primed native40ms synthetic acoustic diagnosis, not actual highlighting/natural-mixture or final test',
        'checkpoint':str(args.checkpoint.resolve()),'checkpoint_sha256':digest,'checkpoint_step':state['step'],
        'initialization':contract['initialization'],'corpus_manifest_sha256':corpus.manifest_sha256,'background_manifest_sha256':music.hash,
        'selection':'same fixed77native dev crops, noise RNG123percondition; distinct dev artists; no test assets',
        'rejected_real_context_crops':rejected,'source_sha256':sha256(Path(__file__)),'test_payloads_opened':False}
    del state
    for profile in (None,5.,0.,-5.):
        rng=random.Random(123);chain=hashlib.sha256();matrices={name:np.zeros((40,40),dtype=np.int64) for name in ('raw','corrected')}
        voice_false=voice_silence=0
        for record in records:
            if time()>=args.deadline:raise TimeoutError('Work-period deadline')
            pcm,target,known,metadata=data.example(record,music,rng,profile)
            chain.update(json.dumps(record,sort_keys=True).encode());chain.update(pcm.tobytes());chain.update(target.tobytes());chain.update(known.tobytes())
            with torch.inference_mode():logits,activity=model(torch.from_numpy(pcm)[None])
            logits=logits[0,metadata['first']:metadata['last']].numpy()
            activity=activity[0,metadata['first']:metadata['last']].sigmoid().numpy()
            if logits.shape!=(len(target),40):raise ValueError('Changed native grid')
            for name,values in (('raw',logits),('corrected',logits-np.log(weights))):
                predicted=values.argmax(1);matrices[name]+=np.bincount(target[known]*40+predicted[known],minlength=1600).reshape(40,40)
            silence=known&(target==0);voice_silence+=int(silence.sum());voice_false+=int(np.sum((activity>=.6)&silence))
        metrics={}
        for name,matrix in matrices.items():
            support=matrix.sum(1);correct=matrix.diagonal();present=support>0
            metrics[name]={'known_frames':int(support.sum()),'frame_accuracy':float(correct.sum()/support.sum()),
                'voiced_phone_accuracy':float(correct[1:].sum()/max(1,support[1:].sum())),
                'macro_accuracy_supported_classes':float(np.mean(correct[present]/support[present])),
                'silence_false_phone_rate':float((support[0]-correct[0])/max(1,support[0]))}
        report['conditions'].append({'overlay_db':profile,'input_chain_sha256':chain.hexdigest(),'metrics':metrics,
            'voice_false_positive_fraction_on_manual_silence':voice_false/max(1,voice_silence)})
        atomic_json(args.output/'evaluation.json',report);print(json.dumps(report['conditions'][-1]),flush=True)
    if sha256(args.checkpoint)!=digest:raise ValueError('Checkpoint mutated during diagnosis')
    report['status']='complete';atomic_json(args.output/'evaluation.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','corpus','audit','backgrounds','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--deadline',type=float,required=True);evaluate(parser.parse_args())
