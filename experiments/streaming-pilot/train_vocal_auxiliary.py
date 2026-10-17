"""Own scratch continuation with exact original-studio spectral supervision.

Retain manual NUS dense/onset anchors. Replace harmful latent word-path training
with fixed spectral targets from co-packaged original vocals. No model-generated
lyrics, phone times, teacher features or outside acoustic weights.
"""
import argparse
import json
import os
from pathlib import Path
import random
import shutil
from time import perf_counter,time
import numpy as np
import torch
from data import HERE,ROOT,atomic_json,sha256
from nus48e_corpus import NusCorpus
from nus_phone_onsets import NusPhoneOnsets
from musdb_corpus import MusdbCorpus
from phone_background import Backgrounds,AugmentedCorpus
from vocal_auxiliary import VocalAuxiliary,StudioVocals,supervised_vocals,source_spectrum
from phone_sequence_corpus import mixture_example,phone_rows,row_hash
from train_phone_onsets import onset_loss,average_precision
from train_phone_ce import choose_record,learning_rate
from recovery import process_lock,utc_now


def mixture_loss(model,corpus,vocals,record,weights,device):
    pcm,prefix,_,voice,known=mixture_example(corpus,record)
    received=torch.from_numpy(pcm)[None].to(device)
    dense,_,activity,prediction=supervised_vocals(model,received,
        torch.from_numpy(prefix)[None].to(device) if len(prefix) else None)
    if dense.shape!=(1,len(voice),40):raise ValueError('Changed original mixture frame grid')
    target=source_spectrum(model,torch.from_numpy(vocals.section(record))[None].to(device))
    if prediction.shape!=target.shape or target.shape!=(1,len(voice),81):raise ValueError('Source vocal target clock differs')
    error=(prediction-target).abs().mean(-1)[0]
    reconstruction=error.mean()
    input_error=(source_spectrum(model,received)-target).abs().mean(-1)[0]
    mask=torch.from_numpy(known).to(device);voice_target=torch.from_numpy(voice).to(device)
    activity_loss=torch.nn.functional.binary_cross_entropy_with_logits(activity[0,mask],voice_target[mask]) if known.any() else activity.sum()*0
    value=reconstruction+.1*activity_loss
    if not torch.isfinite(value):raise ValueError('Nonfinite original-vocal supervision')
    negative=known&(voice==0);positive=known&(voice==1)
    dense_probability=(dense[0].detach()-weights.log()).softmax(-1)[:,0].cpu().numpy()
    return value,{'source_vocal_L1':float(reconstruction.detach()),'mixture_input_L1':float(input_error.mean()),
        'weak_activity_BCE':float(activity_loss.detach()),'frames':len(voice),
        'positive_L1_sum':float(error[torch.from_numpy(positive).to(device)].detach().sum()),
        'positive_input_L1_sum':float(input_error[torch.from_numpy(positive).to(device)].sum()),
        'negative_L1_sum':float(error[torch.from_numpy(negative).to(device)].detach().sum()),
        'known_positive':int(positive.sum()),'known_negative':int(negative.sum()),
        'voice_false_positive':int(((activity[0].detach().sigmoid().cpu().numpy()>=.6)&negative).sum()),
        'voice_missed_positive':int(((activity[0].detach().sigmoid().cpu().numpy()<.6)&positive).sum()),
        'dense_silence_positive_sum':float(dense_probability[positive].sum())}


def fit(args):
    if time()>=args.deadline:raise TimeoutError('Work-period deadline')
    if shutil.disk_usage(args.output.parent).free<5*1024**3:raise OSError('Preserve5GiB operating headroom')
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    nus=NusCorpus(args.corpus,args.audit);events=NusPhoneOnsets(nus);music=Backgrounds(args.backgrounds)
    mus=MusdbCorpus(args.mixtures,args.review);vocals=StudioVocals(mus);dense_valid=nus.fixed_validation()
    dev_music=Backgrounds(args.dev_backgrounds,split='valid')
    args.output.mkdir(parents=True,exist_ok=True)
    for origin,name in ((args.parent,'parent.pt'),(args.train_rows,'train-rows.json'),(args.dev_rows,'dev-rows.json')):
        target=args.output/name
        if not target.exists():shutil.copyfile(origin,target)
        if sha256(target)!=sha256(origin):raise ValueError('Frozen source differs: '+name)
    parent=torch.load(args.output/'parent.pt',map_location='cpu',weights_only=False);old=parent['contract'];base=old['parent_contract']
    if (old['architecture']!='mel_phone_frame_onset_events' or old['initialization']!='continued_own_scratch'
            or old.get('training_stage') or old['nus_manifest_sha256']!=nus.manifest_sha256
            or old['audit_sha256']!=nus.audit_sha256 or old['onset_statistics']!=events.training_statistics()
            or base['class_counts']!=nus.class_counts().tolist()):raise ValueError('Require original own timed-onset parent')
    for name,digest in old['sources'].items():
        if sha256(HERE/name)!=digest:raise ValueError('Frozen onset source changed: '+name)
    train=json.loads((args.output/'train-rows.json').read_text());valid=json.loads((args.output/'dev-rows.json').read_text())
    expected_train,_=phone_rows(mus.records['train'])
    rows=mus.records['valid'];rows=[rows[i] for i in np.linspace(0,len(rows)-1,min(160,len(rows)),dtype=int)]
    expected_valid,_=phone_rows(rows)
    if row_hash(train)!=row_hash(expected_train) or row_hash(valid)!=row_hash(expected_valid):raise ValueError('Canonical human-source rows changed')
    if any(mus.songs[row['id']]['split']!=split for split,records in (('train',train),('valid',valid)) for row in records):raise ValueError('Crossed source split')
    source_names=('train_vocal_auxiliary.py','vocal_auxiliary.py','train_phone_onsets.py',
        'phone_sequence_corpus.py','phone_onset_model.py','nus_phone_onsets.py',
        'nus_phone_sequences.py','phone_background.py','phone_model.py','train_phone_ce.py','nus48e.py',
        'nus48e_corpus.py','musdb_corpus.py','prepare_musdb.py','corpus.py','phone_alignment.py',
        'mel_model.py','incremental_model.py','model.py','data.py')
    sources={name:sha256(HERE/name) for name in source_names}
    contract=json.loads(json.dumps({**old,'sources':sources,'training_stage':'own timed-onset continuation with original-studio vocal spectral targets',
        'onset_parent_contract':old,'onset_parent_sha256':sha256(args.output/'parent.pt'),'onset_parent_step':parent['step'],
        'initialization_scope':'continued own scratch onset1000backbone/heads, fresh81channel vocal spectral projection; no outside learned features',
        'training_model':'VocalAuxiliary; inference retains original PhoneOnsetAcoustic, auxiliary spectral head removed explicitly on export',
        'spectral_target':'fixed81channel Hann/FFT/mel/log-energy transform of exact original-vocals.wav; no learned teacher, global normalization or new phone times',
        'mixture_manifest_sha256':sha256(args.mixtures/'manifest.json'),'review_sha256':sha256(args.review),
        'background_manifest_sha256':music.hash,'accepted_backgrounds':len(music.clips),
        'dev_background_manifest_sha256':dev_music.hash,'dev_noisy_profile':'fixed original88NUS crops with artist-disjoint screened music at-5dB, seed+8000; synthetic diagnostic only',
        'train_rows_sha256':row_hash(train),'valid_rows_sha256':row_hash(valid),'dense_dev_rows_sha256':row_hash(dense_valid),
        'steps':args.steps,'lr':args.lr,'warmup':100,'seed':args.seed,'microbatch':4,'new_optimizer':True,
        'sampling':'one clean NUS + one random+5/0/-5dB NUS + two actual full-mixture sections, equal gradient weights',
        'loss':'NUS unchanged dense CE +.1voice BCE + weighted onset BCE; mixtures original-vocal spectral L1 +.1screened weak voice BCE; no canonical-phone path or dense-silence anchor',
        'gap_policy':'spectral targets are original audio across each section; weak activity only source-screened author interiors, no coarse edge silence labels',
        'selection':'minimum synthetic-noisy88NUS loss among checkpoints retaining initial clean voiced accuracy within1percentage point; spectral loss alone cannot select a checkpoint',
        'limits':'new original-audio target/auxiliary-head stage, not a pure architecture or initialization control; canonical text fields are unused metadata; no test references'}))
    runpath=args.output/'run.json';latest=args.output/'latest.pt'
    if runpath.exists():
        run=json.loads(runpath.read_text())
        if run['contract']!=contract:raise ValueError('Changed onset-mixture contract')
        if run['status']=='complete':raise FileExistsError('Completed run immutable')
    else:
        source=args.output/'source';source.mkdir()
        for name in source_names:shutil.copyfile(HERE/name,source/name)
        run={'schema':1,'status':'preparing','started_at':utc_now(),'contract':contract,'history':[],
            'train_songs':len({r['id'] for r in train}),'train_sections':len(train),'dev_sections':len(valid),
            'meaning':'real-mixture supervision pilot, no first-listen quality claim'};atomic_json(runpath,run)
    device='cpu' if args.preflight else 'cuda';model=VocalAuxiliary(args.seed).to(device)
    model.initialize_onset_parent(parent['model']);del parent
    weights=torch.tensor(base['class_weights'],device=device);positive_weight=torch.tensor(old['onset_statistics']['positive_weight'],device=device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    rng=random.Random(args.seed);noise_rng=random.Random(args.seed+991);aug=AugmentedCorpus(nus,music,noise_rng)
    step=0;best=float('inf');elapsed=0.;resuming=latest.exists()
    if resuming:
        saved=torch.load(latest,map_location='cpu',weights_only=False)
        if saved['contract']!=contract:raise ValueError('Saved onset-mixture contract differs')
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);step,best,elapsed=saved['step'],saved['best'],saved['elapsed']
        rng.setstate(saved['rng']);noise_rng.setstate(saved['noise_rng']);torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state(saved['cuda_rng'])
        run['history']=[r for r in run['history'] if r['step']<=step];del saved
    started=perf_counter()
    def update():
        model.train();optimizer.zero_grad(set_to_none=True);values=[];examples=[]
        for index in range(2):
            aug.snr_db=None if index==0 else noise_rng.choice([5.,0.,-5.]);record=choose_record(nus,rng)
            value,detail=onset_loss(model,aug,events,record,weights,positive_weight,device)
            (value/4).backward();values.append(float(value.detach()));examples.append({'source':'NUS','record':record,'profile':aug.snr_db,**detail})
        for index in range(2):
            record=rng.choice(train);value,detail=mixture_loss(model,mus,vocals,record,weights,device)
            (value/4).backward();values.append(float(value.detach()));examples.append({'source':'MUSDB','id':record['id'],'line':record['line'],**detail})
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5)
        if not torch.isfinite(norm):raise ValueError('Nonfinite onset-mixture gradients')
        optimizer.step();return values,float(norm),examples
    if args.preflight:
        values,norm,examples=update();run.update(status='complete',mode='CPU4example_gradient_preflight_ONLY',losses=values,
            gradient_norm=norm,examples=examples,elapsed_seconds=perf_counter()-started)
        atomic_json(runpath,run);print(json.dumps({k:run[k] for k in ('status','mode','losses','gradient_norm','elapsed_seconds')}),flush=True);return
    torch.cuda.reset_peak_memory_stats()
    def save(path):
        temporary=path.with_suffix('.tmp');torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'step':step,'best':best,
            'rng':rng.getstate(),'noise_rng':noise_rng.getstate(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),
            'elapsed':elapsed+perf_counter()-started,'contract':contract},temporary);temporary.replace(path)
    def validate():
        model.eval();dense=[];mixture=[];matrix=np.zeros((40,40),dtype=np.int64);probabilities=[];targets=[];details=[]
        noisy_values=[];noisy_matrix=np.zeros((40,40),dtype=np.int64)
        noisy=AugmentedCorpus(nus,dev_music,random.Random(args.seed+8000));noisy.snr_db=-5.
        # no_grad deliberately matches the verified TorchScript-autograd resume contract.
        with torch.no_grad():
            for record in dense_valid:
                value,detail=onset_loss(model,nus,events,record,weights,positive_weight,device,measure=True)
                dense.append(float(value));matrix+=detail['confusion'];probabilities.append(detail['onset_probability']);targets.append(detail['onset_targets'])
                noise_value,noise_detail=onset_loss(model,noisy,events,record,weights,positive_weight,device,measure=True)
                noisy_values.append(float(noise_value));noisy_matrix+=noise_detail['confusion']
            for record in valid:
                value,detail=mixture_loss(model,mus,vocals,record,weights,device);mixture.append(float(value));details.append(detail)
        return {'loss':float((np.mean(dense)+np.mean(mixture))/2),'NUS_loss':float(np.mean(dense)),
            'voiced_phone_accuracy':float(matrix.diagonal()[1:].sum()/max(1,matrix[1:].sum())),
            'onset_average_precision':average_precision(np.concatenate(targets),np.concatenate(probabilities)),
            'noisy_NUS_loss':float(np.mean(noisy_values)),
            'noisy_voiced_phone_accuracy':float(noisy_matrix.diagonal()[1:].sum()/max(1,noisy_matrix[1:].sum())),
            'mixture_loss':float(np.mean(mixture)),'source_vocal_L1':float(np.mean([r['source_vocal_L1'] for r in details])),
            'mixture_input_L1':float(np.mean([r['mixture_input_L1'] for r in details])),
            'weak_positive_vocal_L1':sum(r['positive_L1_sum'] for r in details)/max(1,sum(r['known_positive'] for r in details)),
            'weak_positive_input_L1':sum(r['positive_input_L1_sum'] for r in details)/max(1,sum(r['known_positive'] for r in details)),
            'weak_negative_vocal_L1':sum(r['negative_L1_sum'] for r in details)/max(1,sum(r['known_negative'] for r in details)),
            'weak_negative_voice_false_rate':sum(r['voice_false_positive'] for r in details)/max(1,sum(r['known_negative'] for r in details)),
            'weak_positive_voice_miss_rate':sum(r['voice_missed_positive'] for r in details)/max(1,sum(r['known_positive'] for r in details)),
            'dense_silence_on_weak_positive':sum(r['dense_silence_positive_sum'] for r in details)/max(1,sum(r['known_positive'] for r in details))}
    if not resuming:
        scores=validate();best=scores['noisy_NUS_loss'];run['history'].append({'step':0,'validation':scores,'elapsed_seconds':perf_counter()-started})
        save(args.output/'best.pt');save(latest)
    for key in ('finished_at','step','elapsed_seconds','stop_reason','peak_gpu_bytes','latest_sha256'):run.pop(key,None)
    run.update(status='running',pid=os.getpid());atomic_json(runpath,run)
    while step<args.steps:
        reason='request' if (args.output/'stop-request.json').exists() else 'review' if args.stop_after and step>=args.stop_after else 'deadline' if time()>=args.deadline else 'time' if elapsed+perf_counter()-started>=args.max_seconds else 'storage' if shutil.disk_usage(args.output).free<5*1024**3 else None
        if reason:run.update(status='checkpointed_budget_stop',stop_reason=reason);break
        for group in optimizer.param_groups:group['lr']=learning_rate(step,args.steps,args.lr)
        values,norm,examples=update();step+=1
        if step%args.eval_every==0 or step==args.steps:
            scores=validate();run['history'].append({'step':step,'validation':scores,'last_train_losses':values,
                'last_train_examples':examples,'gradient_norm':norm,'elapsed_seconds':elapsed+perf_counter()-started})
            eligible=scores['voiced_phone_accuracy']>=run['history'][0]['validation']['voiced_phone_accuracy']-.01
            run['history'][-1]['retains_clean_gate']=eligible
            if eligible and scores['noisy_NUS_loss']<best:best=scores['noisy_NUS_loss'];save(args.output/'best.pt')
            save(latest);atomic_json(runpath,run);print(json.dumps(run['history'][-1]),flush=True)
    save(latest);run.update(status='complete' if step==args.steps else run['status'],step=step,finished_at=utc_now(),
        elapsed_seconds=elapsed+perf_counter()-started,peak_gpu_bytes=torch.cuda.max_memory_allocated(),latest_sha256=sha256(latest))
    atomic_json(runpath,run);print(json.dumps({k:run[k] for k in ('status','step','elapsed_seconds','peak_gpu_bytes')}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('parent','corpus','audit','backgrounds','dev-backgrounds','mixtures','review','train-rows','dev-rows','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--seed',type=int,default=0);parser.add_argument('--steps',type=int,default=2000)
    parser.add_argument('--eval-every',type=int,default=100);parser.add_argument('--stop-after',type=int,default=500)
    parser.add_argument('--lr',type=float,default=.0001);parser.add_argument('--max-seconds',type=int,default=2400)
    parser.add_argument('--deadline',type=float,required=True);parser.add_argument('--preflight',action='store_true');args=parser.parse_args()
    if args.steps<=100 or min(args.eval_every,args.max_seconds)<1 or args.stop_after<0:parser.error('Invalid mixture pilot budget')
    learning_rate(0,args.steps,args.lr)
    if args.preflight:fit(args)
    else:
        with process_lock(ROOT/'experiments/streaming-alignment/results/gpu.lock'):fit(args)
