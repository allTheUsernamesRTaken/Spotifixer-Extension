"""Independent sequence-sound projection, matched to the manual-phone baseline.

Same NUS dense-frame supervision and music profiles; sequence targets use source
phone intervals as actually sung, not canonical words or teacher predictions.
Unsafe sequence crops retain masked dense CE only. No MUSDB vocal/text training.
"""
import argparse
from collections import Counter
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
from nus_phone_sequences import NusPhoneSequences
from phone_background import Backgrounds,AugmentedCorpus
from phone_sequence import sequence_supervised_chunk
from phone_separate_sequence import SeparatePhoneSequenceAcoustic as PhoneSequenceAcoustic
from train_phone_ce import choose_record,learning_rate
from train import edit_distance
from recovery import process_lock,utc_now


def joint_loss(model,corpus,sequences,record,weights,device='cpu',measure=False):
    pcm,prefix,target,_=corpus.example(record['id'],record['first'],record['frames'])
    dense,sequence,activity=sequence_supervised_chunk(model,torch.from_numpy(pcm)[None].to(device),
        torch.from_numpy(prefix)[None].to(device) if len(prefix) else None)
    labels=torch.from_numpy(target).to(device);known=labels>=0
    if dense.shape!=(1,len(labels),40) or sequence.shape!=dense.shape or not known.any():raise ValueError('Changed manual phone frame grid')
    ce=torch.nn.functional.cross_entropy(dense[0],labels,weight=weights,ignore_index=-100)
    voice=torch.nn.functional.binary_cross_entropy_with_logits(activity[0,known],(labels[known]>0).float())
    actual,reason=sequences.target(record);ctc=sequence.sum()*0
    if actual is not None:
        tokens=torch.tensor(actual['tokens'],dtype=torch.int64,device=device)
        with torch.backends.cudnn.flags(enabled=False):
            ctc=torch.nn.functional.ctc_loss(sequence.log_softmax(-1).transpose(0,1),tokens,[len(labels)],[len(tokens)],reduction='sum',zero_infinity=False)/len(labels)
    value=ce+.1*voice+ctc
    if not torch.isfinite(value):raise ValueError('Nonfinite original-human-phone joint loss')
    detail={'dense_ce':float(ce.detach()),'voice_BCE':float(voice.detach()),'CTC_per_frame':float(ctc.detach()),
        'sequence_accepted':actual is not None,'sequence_rejection':reason,
        'target_phone_count':len(actual['tokens']) if actual is not None else None,
        'source_interval_indices':actual['source_interval_indices'] if actual is not None else None}
    if measure:
        decoded=torch.unique_consecutive(sequence[0].detach().argmax(-1)).cpu().tolist();decoded=[k for k in decoded if k]
        detail.update(sequence_errors=edit_distance(decoded,actual['tokens']) if actual is not None else None,
            blank_fraction=float((sequence[0].detach().argmax(-1)==0).float().mean()))
        predicted=dense[0].detach().argmax(-1)
        detail['confusion']=torch.bincount(labels[known]*40+predicted[known],minlength=1600).reshape(40,40).cpu().numpy()
    return value,detail


def fit(args):
    if time()>=args.deadline:raise TimeoutError('Work-period deadline')
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    args.output.mkdir(parents=True,exist_ok=True);parent_path=args.output/'parent.pt'
    if not parent_path.exists():shutil.copyfile(args.parent,parent_path)
    if sha256(parent_path)!=sha256(args.parent):raise ValueError('Own scratch parent changed')
    parent=torch.load(parent_path,map_location='cpu',weights_only=False);base=parent['contract']
    if base['architecture']!='mel_phone_frame_ce' or base['initialization']!='scratch' or 'adaptation_contract' in base:
        raise ValueError('Require original own scratch dense-phone parent')
    nus=NusCorpus(args.corpus,args.audit);sequences=NusPhoneSequences(nus);music=Backgrounds(args.backgrounds)
    if nus.manifest_sha256!=base['prepared_manifest_sha256'] or nus.audit_sha256!=base['activity_audit_sha256']:raise ValueError('Human source differs from parent')
    valid=nus.fixed_validation();blank_prior,density=sequences.blank_density_prior()
    source_names=('train_nus_phone_ctc_heads.py','train_nus_phone_ctc.py','phone_separate_sequence.py','nus_phone_sequences.py','phone_sequence.py','phone_model.py','phone_background.py',
        'nus48e.py','nus48e_corpus.py','train_phone_ce.py','train.py','model.py','mel_model.py','incremental_model.py','data.py')
    sources={name:sha256(HERE/name) for name in source_names}
    for name in ('phone_model.py','nus48e.py','model.py','mel_model.py','incremental_model.py'):
        if sources[name]!=base['sources'][name]:raise ValueError('Parent acoustic implementation changed')
    contract=json.loads(json.dumps({'architecture':'mel_phone_frame_ce_independent_sequence','initialization':'continued_own_scratch',
        'initialization_scope':'own fully scratch-initialized dense parent; independent CTC sounds copied from own sound rows, separate blank fresh with same original-training-phone density intercept',
        'sequence_head':'independent39sound projection versus shared dense sound logits; same initial sound/blank weights, shared acoustic trunk, no external acoustic weights',
        'parent_sha256':sha256(parent_path),'parent_step':parent['step'],'parent_contract':base,'sources':sources,
        'nus_manifest_sha256':nus.manifest_sha256,'audit_sha256':nus.audit_sha256,'background_manifest_sha256':music.hash,
        'accepted_backgrounds':len(music.clips),'profiles':[None,5.,0.,-5.],'seed':args.seed,'steps':args.steps,'lr':args.lr,
        'warmup':100,'microbatch':4,'prime_seconds':8.,'dense_output0':'human_annotated_silence','sequence_output0':'separate_learned_CTC_blank',
        'blank_initial_prior':blank_prior,'blank_density_source':density,'sequence_labels':'original human sung-phone intervals in source order; adjacent repeats retained',
        'sequence_crop_policy':'reject unknown centers, source gaps/overlaps, nonzero word markers, zero phones and tiny clipped edge phones; keep dense CE mask',
        'loss':'same dense inverse-sqrt weighted CE +.1human voice BCE + actual manual-phone CTC summed NLL/output frames on eligible crops',
        'selection':'mean fixed88dense+voice loss plus mean eligible original-phone CTC/frame; diagnostic, not highlighting acceptance',
        'lineage':'new objective on original NUS source; no MUSDB vocal/text labels, no external acoustic weights, no phone-time teacher or invented transcription',
        'limits':'same singer-held-out NUS dev/compositions overlap, synthetic overlays; no independent test or real-mixture quality inference'}))
    runpath=args.output/'run.json';latest=args.output/'latest.pt'
    if runpath.exists():
        run=json.loads(runpath.read_text())
        if run['contract']!=contract:raise ValueError('Changed original-human-phone CTC contract')
        if run['status']=='complete':raise FileExistsError('Completed run immutable')
    else:
        source=args.output/'source';source.mkdir()
        for name in source_names:shutil.copyfile(HERE/name,source/name)
        run={'schema':1,'status':'preparing','started_at':utc_now(),'contract':contract,'history':[],
            'train_recordings':len(nus.splits['train']),'dev_recordings':len(nus.splits['valid']),
            'meaning':'own scratch-lineage direct manual-phone CTC head-sharing control, not feature success'};atomic_json(runpath,run)
    device='cpu' if args.preflight else 'cuda';model=PhoneSequenceAcoustic(args.seed).to(device)
    model.initialize_parent(parent['model'],blank_prior);del parent
    weights=torch.tensor(base['class_weights'],device=device);optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    rng=random.Random(args.seed);noise_rng=random.Random(args.seed+991);aug=AugmentedCorpus(nus,music,noise_rng)
    step=0;best=float('inf');elapsed=0.;resuming=latest.exists();accepted=Counter()
    if resuming:
        saved=torch.load(latest,map_location='cpu',weights_only=False)
        if saved['contract']!=contract:raise ValueError('Saved sequence contract differs')
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);step,best,elapsed=saved['step'],saved['best'],saved['elapsed']
        rng.setstate(saved['rng']);noise_rng.setstate(saved['noise_rng']);torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state(saved['cuda_rng'])
        accepted.update(saved['target_counts']);run['history']=[r for r in run['history'] if r['step']<=step];del saved
    started=perf_counter()
    def update():
        model.train();optimizer.zero_grad(set_to_none=True);values=[];examples=[]
        for profile in contract['profiles']:
            aug.snr_db=profile;record=choose_record(nus,rng)
            value,detail=joint_loss(model,aug,sequences,record,weights,device);(value/4).backward()
            values.append(float(value.detach()));examples.append({'record':record,'profile':profile,**detail})
            accepted['accepted' if detail['sequence_accepted'] else detail['sequence_rejection']]+=1
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5)
        if not torch.isfinite(norm):raise ValueError('Nonfinite original-phone CTC gradient')
        optimizer.step();return values,float(norm),examples
    if args.preflight:
        values,norm,examples=update();run.update(status='complete',mode='CPU4example_gradient_preflight_ONLY',losses=values,
            gradient_norm=norm,examples=examples,target_counts=dict(accepted),elapsed_seconds=perf_counter()-started)
        atomic_json(runpath,run);print(json.dumps({k:run[k] for k in ('status','mode','losses','gradient_norm','target_counts','elapsed_seconds')}),flush=True);return
    torch.cuda.reset_peak_memory_stats()
    def save(path):
        temporary=path.with_suffix('.tmp');torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'step':step,'best':best,
            'rng':rng.getstate(),'noise_rng':noise_rng.getstate(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),
            'elapsed':elapsed+perf_counter()-started,'target_counts':dict(accepted),'contract':contract},temporary);temporary.replace(path)
    def validate():
        model.eval();dense=[];ctc=[];matrix=np.zeros((40,40),dtype=np.int64);rejections=Counter();phones=errors=0;blanks=[]
        with torch.no_grad():
            for record in valid:
                _,detail=joint_loss(model,nus,sequences,record,weights,device,measure=True)
                dense.append(detail['dense_ce']+.1*detail['voice_BCE']);matrix+=detail['confusion'];blanks.append(detail['blank_fraction'])
                if detail['sequence_accepted']:
                    ctc.append(detail['CTC_per_frame']);phones+=detail['target_phone_count'];errors+=detail['sequence_errors']
                else:rejections[detail['sequence_rejection']]+=1
        if not ctc:raise ValueError('No direct human sequence validation crops')
        return {'loss':float(np.mean(dense)+np.mean(ctc)),'dense_loss':float(np.mean(dense)),'CTC_per_frame':float(np.mean(ctc)),
            'voiced_phone_accuracy':float(matrix.diagonal()[1:].sum()/max(1,matrix[1:].sum())),
            'original_human_phone_error_rate':errors/max(1,phones),'sequence_reference_phones':phones,'sequence_reference_errors':errors,
            'sequence_crops':len(ctc),'sequence_rejections':dict(rejections),'mean_blank_fraction':float(np.mean(blanks))}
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
                'gradient_norm':norm,'target_counts':dict(accepted),'elapsed_seconds':elapsed+perf_counter()-started})
            if scores['loss']<best:best=scores['loss'];save(args.output/'best.pt')
            save(latest);atomic_json(runpath,run);print(json.dumps(run['history'][-1]),flush=True)
    save(latest);run.update(status='complete' if step==args.steps else run['status'],step=step,finished_at=utc_now(),
        elapsed_seconds=elapsed+perf_counter()-started,peak_gpu_bytes=torch.cuda.max_memory_allocated(),latest_sha256=sha256(latest))
    atomic_json(runpath,run);print(json.dumps({k:run[k] for k in ('status','step','elapsed_seconds','peak_gpu_bytes')}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('parent','corpus','audit','backgrounds','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--seed',type=int,default=0);parser.add_argument('--steps',type=int,default=2000)
    parser.add_argument('--eval-every',type=int,default=100);parser.add_argument('--stop-after',type=int,default=250)
    parser.add_argument('--lr',type=float,default=.0001);parser.add_argument('--max-seconds',type=int,default=2400)
    parser.add_argument('--deadline',type=float,required=True);parser.add_argument('--preflight',action='store_true');args=parser.parse_args()
    if args.steps<=100 or min(args.eval_every,args.max_seconds)<1 or args.stop_after<0:parser.error('Invalid direct manual-phone CTC budget')
    learning_rate(0,args.steps,args.lr)
    if args.preflight:fit(args)
    else:
        with process_lock(ROOT/'experiments/streaming-alignment/results/gpu.lock'):fit(args)
