"""One diagnosed sequence-loss balance intervention from a frozen own parent.

Same sampled rows/RNG, AdamW moments, LR schedule, frame CE and weak activity.
Only the CTC coefficient changes; the unweighted validation selector is retained.
The control continues train_phone_sequence.py from the same1000update state.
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
from musdb_corpus import MusdbCorpus
from phone_background import Backgrounds,AugmentedCorpus
from phone_sequence import PhoneSequenceAcoustic,sequence_supervised_chunk
from phone_sequence_corpus import mixture_example,row_hash
from train_phone_ce import choose_record,cropped_loss,learning_rate
from train_phone_sequence import canonical_contract,mixture_loss
from train import edit_distance
from recovery import process_lock,utc_now


def sequence_loss_components(model,corpus,record,device='cuda',measure=False):
    pcm,prefix,target,voice,known=mixture_example(corpus,record)
    _,sequence,activity=sequence_supervised_chunk(model,torch.from_numpy(pcm)[None].to(device),
        torch.from_numpy(prefix)[None].to(device) if len(prefix) else None)
    if sequence.shape!=(1,len(voice),40):raise ValueError('Changed mixture clock')
    with torch.backends.cudnn.flags(enabled=False):
        ctc=torch.nn.functional.ctc_loss(sequence.log_softmax(-1).transpose(0,1),torch.from_numpy(target).to(device),
            [sequence.shape[1]],[len(target)],reduction='sum',zero_infinity=False)/sequence.shape[1]
    mask=torch.from_numpy(known).to(device)
    voice_loss=torch.nn.functional.binary_cross_entropy_with_logits(activity[0,mask],torch.from_numpy(voice).to(device)[mask]) if known.any() else activity.sum()*0
    return (ctc,voice_loss,sequence,target) if measure else (ctc,voice_loss)


def balanced_mixture_loss(model,corpus,record,weight,device='cuda'):
    if not 1<=weight<=8:raise ValueError('Unsupported declared CTC coefficient')
    ctc,voice_loss,sequence,target=sequence_loss_components(model,corpus,record,device,measure=True)
    value=weight*ctc+.1*voice_loss
    if not torch.isfinite(value):raise ValueError('Nonfinite balanced CTC loss')
    decoded=sequence[0].detach().argmax(-1)
    prediction=[v for v in torch.unique_consecutive(decoded).cpu().tolist() if v]
    return value,{'unweighted_ctc':float(ctc.detach()),'unchanged_voice_loss':float(voice_loss.detach()),
        'phones':len(target),'errors':edit_distance(prediction,target.tolist()),'blank_fraction':float((decoded==0).float().mean())}


def fit(args):
    if time()>=args.deadline:raise TimeoutError('Work-period deadline')
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    args.output.mkdir(parents=True,exist_ok=True)
    for source,name in ((args.parent,'parent.pt'),(args.parent_best,'parent-best.pt')):
        target=args.output/name
        if not target.exists():shutil.copyfile(source,target)
        if sha256(target)!=sha256(source):raise ValueError('Frozen own parent changed')
    parent=torch.load(args.output/'parent.pt',map_location='cpu',weights_only=False)
    parent_best=torch.load(args.output/'parent-best.pt',map_location='cpu',weights_only=False)
    old=canonical_contract(parent['contract'])
    if (old['architecture']!='mel_phone_frame_ce_sequence' or old.get('training_CTC_weight',1)!=1
            or parent_best['best']!=parent['best'] or parent_best['step']>parent['step']
            or canonical_contract(parent_best['contract'])!=old):raise ValueError('Require same own control lineage and its selected best')
    if not parent['step']<args.stop_after<=old['steps']:raise ValueError('Continuation outside the original scheduled update budget')
    for name,digest in old['sources'].items():
        if sha256(HERE/name)!=digest:raise ValueError('Parent implementation changed: '+name)
    nus=NusCorpus(args.corpus,args.audit);mus=MusdbCorpus(args.mixtures,args.review);music=Backgrounds(args.backgrounds)
    train=json.loads(args.train_rows.read_text());valid=json.loads(args.dev_rows.read_text());dense_valid=nus.fixed_validation()
    if (row_hash(train)!=old['train_rows_sha256'] or row_hash(valid)!=old['valid_rows_sha256']
            or row_hash(dense_valid)!=old['dense_validation_sha256'] or nus.manifest_sha256!=old['nus_manifest_sha256']
            or nus.audit_sha256!=old['audit_sha256'] or sha256(args.mixtures/'manifest.json')!=old['mixture_manifest_sha256']
            or sha256(args.review)!=old['review_sha256'] or music.hash!=old['background_manifest_sha256']):raise ValueError('Paired source/rows differ')
    if any(mus.songs[r['id']]['split']!=split for split,rows in (('train',train),('valid',valid)) for r in rows):raise ValueError('Split mismatch')
    contract={**old,'sources':{**old['sources'],'continue_phone_sequence.py':sha256(__file__)},
        'parent_sequence_sha256':sha256(args.output/'parent.pt'),'parent_sequence_step':parent['step'],
        'parent_best_sha256':sha256(args.output/'parent-best.pt'),'training_CTC_weight':args.ctc_weight,
        'intervention':'Only real-mixture CTC multiplied; weak activity stays.1,dense frame objectives unchanged',
        'paired_control':'same1000step parent, rows, crop/noise RNG, optimizer,3000step LR schedule and unweighted dev selector',
        'diagnosis':'875step12training-crop shared-trunk sequence/dense raw mean gradient norm ratio.125; raw norms are not AdamW update magnitudes'}
    latest=args.output/'latest.pt';runpath=args.output/'run.json'
    if runpath.exists():
        run=json.loads(runpath.read_text())
        if run['contract']!=contract:raise ValueError('Continuation contract differs')
        if run['status']=='complete':raise FileExistsError('Completed intervention immutable')
    else:
        source=args.output/'source';source.mkdir()
        for name in contract['sources']:shutil.copyfile(HERE/name,source/name)
        run={'schema':1,'status':'preparing','started_at':utc_now(),'contract':contract,'history':[],
            'meaning':'own scratch-lineage paired CTC-weight intervention, not architecture/data scaling or feature success'}
    model=PhoneSequenceAcoustic(old['seed']).cuda();weights=torch.tensor(old['class_weights'],device='cuda')
    state=torch.load(latest,map_location='cpu',weights_only=False) if latest.exists() else parent
    if latest.exists() and state['contract']!=contract:raise ValueError('Saved continuation contract differs')
    model.load_state_dict(state['model']);optimizer=torch.optim.AdamW(model.parameters(),lr=old['lr'],weight_decay=.01)
    optimizer.load_state_dict(state['optimizer']);rng=random.Random();rng.setstate(state['rng']);noise_rng=random.Random();noise_rng.setstate(state['noise_rng'])
    torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state(state['cuda_rng'])
    step,best,elapsed=state['step'],state['best'],state['elapsed'];run['history']=[r for r in run['history'] if r['step']<=step]
    if not (args.output/'best.pt').exists():torch.save({**parent_best,'contract':contract},args.output/'best.pt')
    del state,parent,parent_best;aug=AugmentedCorpus(nus,music,noise_rng);started=perf_counter();torch.cuda.reset_peak_memory_stats()
    def save(path):
        temporary=path.with_suffix('.tmp')
        torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'step':step,'best':best,'rng':rng.getstate(),
            'noise_rng':noise_rng.getstate(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),
            'elapsed':elapsed+perf_counter()-started,'contract':contract},temporary);temporary.replace(path)
    def validate():
        model.eval();dense=[];seq=[];details=[];matrix=np.zeros((40,40),dtype=np.int64)
        with torch.inference_mode():
            for record in dense_valid:
                value,detail=cropped_loss(model,nus,record,weights,measure=True);dense.append(float(value));matrix+=detail['confusion']
            for record in valid:
                value,detail=mixture_loss(model,mus,record);seq.append(float(value));details.append(detail)
        return {'loss':float((np.mean(dense)+np.mean(seq))/2),'dense_clean_loss':float(np.mean(dense)),
            'dense_clean_voiced_phone_accuracy':float(matrix.diagonal()[1:].sum()/max(1,matrix[1:].sum())),
            'mixture_sequence_loss':float(np.mean(seq)),
            'mixture_phone_error_rate':sum(r['errors'] for r in details)/max(1,sum(r['phones'] for r in details)),
            'weak_negative_voice_false_rate':sum(r['weak_negative_voice_false'] for r in details)/max(1,sum(r['weak_negative_frames'] for r in details)),
            'mixture_blank_fraction':float(np.mean([r['blank_fraction'] for r in details]))}
    if not latest.exists():
        scores=validate();run['history'].append({'step':step,'validation':scores,'meaning':'parent before intervention'})
        save(latest)
    for key in ('finished_at','stop_reason','step','elapsed_seconds','peak_gpu_bytes','latest_sha256'):run.pop(key,None)
    run.update(status='running',pid=os.getpid());atomic_json(runpath,run)
    while step<args.stop_after:
        reason='request' if (args.output/'stop-request.json').exists() else 'deadline' if time()>=args.deadline else 'time' if elapsed+perf_counter()-started>=args.max_seconds else 'storage' if shutil.disk_usage(args.output).free<5*1024**3 else None
        if reason:run.update(status='checkpointed_budget_stop',stop_reason=reason);break
        model.train();optimizer.zero_grad(set_to_none=True);values=[];examples=[]
        for group in optimizer.param_groups:group['lr']=learning_rate(step,old['steps'],old['lr'])
        for index in range(2):
            aug.snr_db=None if index==0 else noise_rng.choice([5.,0.,-5.]);record=choose_record(nus,rng)
            value,_=cropped_loss(model,aug,record,weights);(value/4).backward();values.append(float(value.detach()))
            examples.append({'source':'human_frame_CE','record':record,'overlay_db':aug.snr_db})
        for index in range(2):
            record=rng.choice(train);value,detail=balanced_mixture_loss(model,mus,record,args.ctc_weight)
            (value/4).backward();values.append(float(value.detach()));examples.append({'source':'human_word_CTC','id':record['id'],'line':record['line'],'detail':detail})
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5)
        if not torch.isfinite(norm):raise ValueError('Nonfinite gradients')
        optimizer.step();step+=1
        if step%args.eval_every==0 or step==args.stop_after:
            scores=validate();run['history'].append({'step':step,'validation':scores,'last_train_losses':values,'last_train_examples':examples,
                'gradient_norm':float(norm),'learning_rate':optimizer.param_groups[0]['lr'],'elapsed_seconds':elapsed+perf_counter()-started})
            if scores['loss']<best:best=scores['loss'];save(args.output/'best.pt')
            save(latest);atomic_json(runpath,run);print(json.dumps(run['history'][-1]),flush=True)
    save(latest);run.update(status='complete' if step==args.stop_after else run['status'],step=step,
        finished_at=utc_now(),elapsed_seconds=elapsed+perf_counter()-started,peak_gpu_bytes=torch.cuda.max_memory_allocated(),latest_sha256=sha256(latest))
    atomic_json(runpath,run);print(json.dumps({k:run[k] for k in ('status','step','elapsed_seconds','peak_gpu_bytes')}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('parent','parent-best','corpus','audit','backgrounds','mixtures','review','train-rows','dev-rows','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--ctc-weight',type=float,default=4.);parser.add_argument('--stop-after',type=int,default=2000)
    parser.add_argument('--eval-every',type=int,default=125);parser.add_argument('--max-seconds',type=int,default=2400)
    parser.add_argument('--deadline',type=float,required=True);args=parser.parse_args()
    if not 1<=args.ctc_weight<=8 or min(args.stop_after,args.eval_every,args.max_seconds)<1:parser.error('Invalid intervention budget')
    with process_lock(ROOT/'experiments/streaming-alignment/results/gpu.lock'):fit(args)
