"""Frozen own phone model on whole received clean recordings and pure music.

Only after observations freeze are original frame targets scored. Four singer-
diverse train/dev recordings selected by fixed ID hashing, never model scores.
Pure backgrounds are human no-singing development music; no test assets.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from time import perf_counter,time
import numpy as np
import torch
from data import HERE,atomic_json,sha256
from nus48e_corpus import NusCorpus
from phone_background import Backgrounds
from phone_model import PhoneAcoustic,PhoneStream


def diagnose(args):
    args.output.mkdir(exist_ok=False,parents=True);shutil.copyfile(args.checkpoint,args.output/'checkpoint.pt')
    state=torch.load(args.output/'checkpoint.pt',map_location='cpu',weights_only=False)
    if state['contract']['architecture']!='mel_phone_frame_ce':raise ValueError('Expected own dense human-phone checkpoint')
    for name in ('phone_model.py','nus48e.py','mel_model.py','incremental_model.py','model.py'):
        if state['contract']['sources'][name]!=sha256(HERE/name):raise ValueError('Acoustic implementation changed')
    torch.set_num_threads(4);corpus=NusCorpus(args.corpus,args.audit);backgrounds=Backgrounds(args.backgrounds,'valid')
    if state['contract']['prepared_manifest_sha256']!=corpus.manifest_sha256:raise ValueError('Diagnostic source differs')
    model=PhoneAcoustic().eval();model.load_state_dict(state['model'])
    report={'schema':1,'status':'running','checkpoint_sha256':sha256(args.output/'checkpoint.pt'),'checkpoint_step':state['step'],
        'meaning':'Received whole-recording acoustic diagnosis, not lyric highlighting or live/capture proof',
        'selection':'fixed salted source-ID hash,2recordings from distinct singers per train/dev split; no score selection',
        'corpus_sha256':corpus.manifest_sha256,'background_manifest_sha256':backgrounds.hash,'records':[],
        'source_sha256':sha256(__file__),'test_payloads_opened':False}
    weights=np.array(state['contract']['class_weights']);chosen=[]
    for split in ('train','valid'):
        used=set()
        for identity in sorted(corpus.splits[split],key=lambda i:hashlib.sha256(('phone-diagnosis-v1:'+i).encode()).hexdigest()):
            singer=corpus.songs[identity]['row']['singer']
            if singer in used:continue
            used.add(singer);chosen.append((split,identity))
            if len(used)==2:break
    for split,identity in chosen:
        if time()>=args.deadline:raise TimeoutError('Work-period deadline')
        audio=corpus.audio(identity);stream=PhoneStream(model);parts=[];costs=[];previous=0.;queue=0.
        for left in range(0,len(audio),3840):
            if time()>=args.deadline:raise TimeoutError('Work-period deadline')
            packet=audio[left:left+3840];start=perf_counter();probs,voice,times=stream.accept(packet);elapsed=perf_counter()-start
            endpoint=(left+len(packet))/16000;begin=max(endpoint,previous);queue=max(queue,begin-endpoint);previous=begin+elapsed
            costs.append(elapsed);parts.append((probs.numpy(),voice.numpy(),times.numpy()))
        frozen=np.concatenate([r[0] for r in parts]);times=np.concatenate([r[2] for r in parts]);activity=np.concatenate([r[1] for r in parts])
        np.savez_compressed(args.output/(identity+'-received.npz'),log_probs=frozen,voice=activity,times=times)
        # These labels enter only after actual received observations are saved.
        labels=corpus.songs[identity]['labels'];known=labels>=0
        if len(labels)!=len(frozen) or not np.allclose(times,(np.arange(len(labels))*320+200)/16000,atol=1e-9,rtol=0):
            raise ValueError('Received reference frame grid differs')
        corrected=frozen-np.log(weights);corrected-=np.logaddexp.reduce(corrected,axis=1,keepdims=True)
        metrics={}
        for name,values in (('weighted_raw',frozen),('CE_weight_corrected',corrected)):
            predicted=values.argmax(1);voiced=known&(labels>0);silence=known&(labels==0)
            metrics[name]={'frame_accuracy':float(np.mean(predicted[known]==labels[known])),
                'voiced_phone_accuracy':float(np.mean(predicted[voiced]==labels[voiced])),
                'silence_false_phone_rate':float(np.mean(predicted[silence]!=0))}
        report['records'].append({'id':identity,'split':split,'duration_seconds':len(audio)/16000,
            'observation_sha256':sha256(args.output/(identity+'-received.npz')),'metrics':metrics,
            'acoustic_P95_seconds':float(np.quantile(costs,.95)),'max_queue_seconds':queue})
        atomic_json(args.output/'diagnosis.json',report)
    music=[]
    for index in np.linspace(0,len(backgrounds.clips)-1,16,dtype=int):
        if time()>=args.deadline:raise TimeoutError('Work-period deadline')
        stream=PhoneStream(model);parts=[]
        audio=backgrounds.audio(int(index))
        for left in range(0,len(audio),3840):
            probs,voice,times=stream.accept(audio[left:left+3840]);parts.append((probs.numpy(),voice.numpy()))
        probs=np.concatenate([r[0] for r in parts]);voice=np.concatenate([r[1] for r in parts])
        corrected=probs-np.log(weights)
        music.append({'id':backgrounds.clips[index]['id'],'voice_above_point6_fraction':float(np.mean(voice>=.6)),
            'greedy_silence_fraction_raw':float(np.mean(probs.argmax(1)==0)),
            'greedy_silence_fraction_corrected':float(np.mean(corrected.argmax(1)==0))})
    report.update(status='complete',pure_music=music)
    atomic_json(args.output/'diagnosis.json',report)
    print(json.dumps({'checkpoint_step':state['step'],'whole_records':report['records'],
        'pure_music_mean_voice_fraction':float(np.mean([r['voice_above_point6_fraction'] for r in music]))},indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','corpus','audit','backgrounds','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--deadline',type=float,required=True);diagnose(parser.parse_args())
