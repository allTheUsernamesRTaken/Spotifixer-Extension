"""Matched onset training with one explicit accompaniment-strength control.

Dense manual-phone CE +.1voice BCE + balanced onset BCE. No latent CTC timing,
external acoustic weights, teacher-derived boundaries or test references.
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
from phone_background import Backgrounds,AugmentedCorpus
from phone_onset_model import PhoneOnsetAcoustic,supervised_onsets
from train_phone_ce import choose_record,learning_rate
from recovery import process_lock,utc_now


def average_precision(target,probability):
    target=np.asarray(target,dtype=bool);probability=np.asarray(probability,dtype=np.float64)
    if target.shape!=probability.shape or target.ndim!=1 or not np.isfinite(probability).all():raise ValueError('Invalid onset ranking')
    if not target.any():return None
    order=np.argsort(-probability,kind='stable');sorted_probability=probability[order]
    ends=np.r_[np.flatnonzero(np.diff(sorted_probability)!=0),len(target)-1]
    true=np.cumsum(target[order])[ends];recall=true/target.sum();precision=true/(ends+1)
    return float(np.sum(np.diff(np.r_[0.,recall])*precision))


def onset_loss(model,corpus,events,record,weights,positive_weight,device='cpu',measure=False):
    pcm,prefix,labels,_=corpus.example(record['id'],record['first'],record['frames'])
    dense,onset,voice=supervised_onsets(model,torch.from_numpy(pcm)[None].to(device),torch.from_numpy(prefix)[None].to(device) if len(prefix) else None)
    original=torch.from_numpy(labels).to(device);known=original>=0;binary,mask=events.target(record)
    if dense.shape!=(1,len(labels),40) or onset.shape!=(1,len(labels)) or not known.any():raise ValueError('Original onset/dense grid changed')
    ce=torch.nn.functional.cross_entropy(dense[0],original,weight=weights,ignore_index=-100)
    voicing=torch.nn.functional.binary_cross_entropy_with_logits(voice[0,known],(original[known]>0).float())
    mask_tensor=torch.from_numpy(mask).to(device);binary_tensor=torch.from_numpy(binary).to(device)
    boundary=torch.nn.functional.binary_cross_entropy_with_logits(onset[0,mask_tensor],binary_tensor[mask_tensor],
        pos_weight=positive_weight) if mask.any() else onset.sum()*0
    value=ce+.1*voicing+boundary
    if not torch.isfinite(value):raise ValueError('Nonfinite directly timed onset loss')
    detail={'dense_ce':float(ce.detach()),'voice_BCE':float(voicing.detach()),'onset_BCE':float(boundary.detach()),
        'known_onset_frames':int(mask.sum()),'positive_onsets':int(binary[mask].sum())}
    if measure:
        predicted=dense[0].detach().argmax(-1)
        detail['confusion']=torch.bincount(original[known]*40+predicted[known],minlength=1600).reshape(40,40).cpu().numpy()
        probability=(onset[0].detach()-positive_weight.log()).sigmoid().cpu().numpy()
        detail['onset_probability']=probability[mask];detail['onset_targets']=binary[mask].astype(bool)
    return value,detail


def fit(args):
    if time()>=args.deadline:raise TimeoutError('Work-period deadline')
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    corpus=NusCorpus(args.corpus,args.audit);events=NusPhoneOnsets(corpus);statistics=events.training_statistics()
    source_audit=json.loads(args.onset_audit.read_text())
    if source_audit['status']!='complete' or source_audit['manifest_sha256']!=corpus.manifest_sha256 or source_audit['training_statistics']!=statistics:
        raise ValueError('Original onset source audit differs')
    for name,digest in source_audit['source_sha256'].items():
        if sha256(HERE/name)!=digest:raise ValueError('Onset conversion changed: '+name)
    music=Backgrounds(args.backgrounds);valid=corpus.fixed_validation()
    args.output.mkdir(parents=True,exist_ok=True);parent_path=args.output/'parent.pt'
    if not parent_path.exists():shutil.copyfile(args.parent,parent_path)
    if sha256(parent_path)!=sha256(args.parent):raise ValueError('Own original parent changed')
    parent=torch.load(parent_path,map_location='cpu',weights_only=False);base=parent['contract']
    if (base['architecture']!='mel_phone_frame_ce' or base['initialization']!='scratch' or 'adaptation_contract' in base
            or base['prepared_manifest_sha256']!=corpus.manifest_sha256 or base['activity_audit_sha256']!=corpus.audit_sha256
            or base['class_counts']!=corpus.class_counts().tolist()):raise ValueError('Require own hash-bound original dense-phone parent')
    source_names=('train_phone_onsets_profile.py','train_phone_onsets.py','phone_onset_model.py','nus_phone_onsets.py','nus_phone_sequences.py','phone_background.py',
        'phone_model.py','nus48e.py','nus48e_corpus.py','train_phone_ce.py','model.py','mel_model.py','incremental_model.py','data.py')
    sources={name:sha256(HERE/name) for name in source_names}
    for name in ('phone_model.py','nus48e.py','model.py','mel_model.py','incremental_model.py'):
        if sources[name]!=base['sources'][name]:raise ValueError('Own parent acoustic implementation changed')
    contract=json.loads(json.dumps({'architecture':'mel_phone_frame_onset_events','initialization':'continued_own_scratch',
        'initialization_scope':'own fully scratch-trained dense parent retained; new512input onset projection freshly initialized, no outside acoustic weights',
        'parent_sha256':sha256(parent_path),'parent_step':parent['step'],'parent_contract':base,'sources':sources,
        'nus_manifest_sha256':corpus.manifest_sha256,'audit_sha256':corpus.audit_sha256,'onset_source_audit_sha256':sha256(args.onset_audit),
        'background_manifest_sha256':music.hash,'accepted_backgrounds':len(music.clips),
        'profiles':[None,5.,0.,-5.] if args.profiles=='original' else [None,0.,-5.,-10.],
        'profile_control':'same original own overlay3250parent/onset initialization, crops/noise RNG, loss and2000schedule; only accompaniment strengths change; no mixture-word paths',
        'seed':args.seed,'steps':args.steps,'lr':args.lr,'warmup':100,'microbatch':4,'prime_seconds':8.,
        'onset_statistics':statistics,'dense_output0':'human_annotated_silence','event_output0':'no_new_phone_onset_NOT_silence_NOT_CTC_repeat_blank',
        'onset_targets':'one at first original20ms center within each original positive phone interval; unresolvable/ambiguous starts masked, source clocks unchanged',
        'input':'same cached spectral CNN/GRU; onset head sees current hidden and causal hidden difference, no future frame',
        'loss':'same dense weighted CE +.1manual voice BCE + onset BCE weighted by original train negative/positive ratio',
        'selection':'minimum mean fixed88combined loss; diagnostic, not highlighting acceptance',
        'event_distribution':'undo onset positive-weight log odds; event1:40 conditioned nonsilence dense sound probabilities after undoing CE weights; no train-prior/dwell correction',
        'limits':'derived timing targets, not human event0/CTC labels; singer-held-out NUS dev/compositions overlap and synthetic overlays; no test or natural-mixture success claim'}))
    latest=args.output/'latest.pt';runpath=args.output/'run.json'
    if runpath.exists():
        run=json.loads(runpath.read_text())
        if run['contract']!=contract:raise ValueError('Changed directly supervised onset contract')
        if run['status']=='complete':raise FileExistsError('Completed run immutable')
    else:
        source=args.output/'source';source.mkdir()
        for name in source_names:shutil.copyfile(HERE/name,source/name)
        run={'schema':1,'status':'preparing','started_at':utc_now(),'contract':contract,'history':[],
            'train_recordings':len(corpus.splits['train']),'dev_recordings':len(corpus.splits['valid']),
            'meaning':'directly timed phonetic onset investigation, not first-listen feature success'};atomic_json(runpath,run)
    device='cpu' if args.preflight else 'cuda';model=PhoneOnsetAcoustic(args.seed).to(device);model.initialize_parent(parent['model']);del parent
    weights=torch.tensor(base['class_weights'],device=device);positive_weight=torch.tensor(statistics['positive_weight'],device=device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    rng=random.Random(args.seed);noise_rng=random.Random(args.seed+991);aug=AugmentedCorpus(corpus,music,noise_rng)
    step=0;best=float('inf');elapsed=0.;resuming=latest.exists()
    if resuming:
        saved=torch.load(latest,map_location='cpu',weights_only=False)
        if saved['contract']!=contract:raise ValueError('Saved onset contract differs')
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);step,best,elapsed=saved['step'],saved['best'],saved['elapsed']
        rng.setstate(saved['rng']);noise_rng.setstate(saved['noise_rng']);torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state(saved['cuda_rng'])
        run['history']=[row for row in run['history'] if row['step']<=step];del saved
    started=perf_counter()
    def update():
        model.train();optimizer.zero_grad(set_to_none=True);values=[];examples=[]
        for profile in contract['profiles']:
            aug.snr_db=profile;record=choose_record(corpus,rng)
            value,detail=onset_loss(model,aug,events,record,weights,positive_weight,device);(value/4).backward()
            values.append(float(value.detach()));examples.append({'record':record,'profile':profile,**detail})
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5)
        if not torch.isfinite(norm):raise ValueError('Nonfinite onset gradients')
        optimizer.step();return values,float(norm),examples
    if args.preflight:
        values,norm,examples=update();run.update(status='complete',mode='CPU4example_gradient_preflight_ONLY',losses=values,
            gradient_norm=norm,examples=examples,elapsed_seconds=perf_counter()-started)
        atomic_json(runpath,run);print(json.dumps({key:run[key] for key in ('status','mode','losses','gradient_norm','elapsed_seconds')}),flush=True);return
    torch.cuda.reset_peak_memory_stats()
    def save(path):
        temporary=path.with_suffix('.tmp');torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'step':step,'best':best,
            'rng':rng.getstate(),'noise_rng':noise_rng.getstate(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),
            'elapsed':elapsed+perf_counter()-started,'contract':contract},temporary);temporary.replace(path)
    def validate():
        model.eval();losses=[];matrix=np.zeros((40,40),dtype=np.int64);probabilities=[];targets=[]
        with torch.no_grad():
            for record in valid:
                value,detail=onset_loss(model,corpus,events,record,weights,positive_weight,device,measure=True)
                losses.append(float(value));matrix+=detail['confusion'];probabilities.append(detail['onset_probability']);targets.append(detail['onset_targets'])
        probability=np.concatenate(probabilities);target=np.concatenate(targets);predicted=probability>=.5
        tp=int(np.sum(predicted&target));fp=int(np.sum(predicted&~target));fn=int(np.sum(~predicted&target))
        return {'loss':float(np.mean(losses)),'voiced_phone_accuracy':float(matrix.diagonal()[1:].sum()/max(1,matrix[1:].sum())),
            'onset_average_precision':average_precision(target,probability),'onset_positive_fraction':float(target.mean()),
            'onset_grid_counts_at_point5':{'true_positive':tp,'false_positive':fp,'false_negative':fn,'known_frames':len(target)},
            'onset_grid_precision_at_point5':tp/max(1,tp+fp),'onset_grid_recall_at_point5':tp/max(1,tp+fn)}
    if not resuming:
        scores=validate();best=scores['loss'];run['history'].append({'step':0,'validation':scores,'elapsed_seconds':perf_counter()-started})
        save(args.output/'best.pt');save(latest)
    for key in ('finished_at','step','stop_reason','elapsed_seconds','peak_gpu_bytes','latest_sha256'):run.pop(key,None)
    run.update(status='running',pid=os.getpid());atomic_json(runpath,run)
    while step<args.steps:
        reason='request' if (args.output/'stop-request.json').exists() else 'review' if args.stop_after and step>=args.stop_after else 'deadline' if time()>=args.deadline else 'time' if elapsed+perf_counter()-started>=args.max_seconds else 'storage' if shutil.disk_usage(args.output).free<5*1024**3 else None
        if reason:run.update(status='checkpointed_budget_stop',stop_reason=reason);break
        for group in optimizer.param_groups:group['lr']=learning_rate(step,args.steps,args.lr)
        values,norm,examples=update();step+=1
        if step%args.eval_every==0 or step==args.steps:
            scores=validate();run['history'].append({'step':step,'validation':scores,'last_train_losses':values,'last_train_examples':examples,
                'gradient_norm':norm,'elapsed_seconds':elapsed+perf_counter()-started})
            if scores['loss']<best:best=scores['loss'];save(args.output/'best.pt')
            save(latest);atomic_json(runpath,run);print(json.dumps(run['history'][-1]),flush=True)
    save(latest);run.update(status='complete' if step==args.steps else run['status'],step=step,finished_at=utc_now(),
        elapsed_seconds=elapsed+perf_counter()-started,peak_gpu_bytes=torch.cuda.max_memory_allocated(),latest_sha256=sha256(latest))
    atomic_json(runpath,run);print(json.dumps({key:run[key] for key in ('status','step','elapsed_seconds','peak_gpu_bytes')}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('parent','corpus','audit','onset-audit','backgrounds','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--seed',type=int,default=0);parser.add_argument('--steps',type=int,default=2000)
    parser.add_argument('--eval-every',type=int,default=100);parser.add_argument('--stop-after',type=int,default=300)
    parser.add_argument('--lr',type=float,default=.0001);parser.add_argument('--max-seconds',type=int,default=1200)
    parser.add_argument('--profiles',choices=('original','hard'),required=True)
    parser.add_argument('--deadline',type=float,required=True);parser.add_argument('--preflight',action='store_true');args=parser.parse_args()
    if args.steps<=100 or min(args.eval_every,args.max_seconds)<1 or args.stop_after<0:parser.error('Invalid onset pilot budget')
    learning_rate(0,args.steps,args.lr)
    if args.preflight:fit(args)
    else:
        with process_lock(ROOT/'experiments/streaming-alignment/results/gpu.lock'):fit(args)
