"""Continue own scratch phone lineage with actual-mixture human-word CTC.

Two dense human-frame examples (one clean, one music overlay) anchor sounds;
two real-mixture author sections supply sequence supervision. No inferred phone
times, teacher sounds, held-out test references or original stems as inputs.
This changes data/objective, not an initialization-only controlled comparison.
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
from phone_sequence_corpus import phone_rows,row_hash,mixture_example
from train_phone_ce import class_weights,choose_record,cropped_loss,learning_rate
from train import edit_distance
from recovery import process_lock,utc_now


def canonical_contract(value):
    """JSON and torch checkpoints must compare the same serialized values."""
    return json.loads(json.dumps(value,sort_keys=True))


def validate_repair_fork(previous,current,old_trainer_sha256):
    previous=canonical_contract(previous);expected=canonical_contract(current)
    name='train_phone_sequence.py'
    if previous['sources'][name]!=old_trainer_sha256:raise ValueError('Original trainer snapshot changed')
    expected['sources'][name]=old_trainer_sha256
    if previous!=expected:raise ValueError('Resume fork changes more than trainer serialization handling')


def mixture_loss(model,corpus,record,device='cuda'):
    pcm,prefix,target,voice,known=mixture_example(corpus,record)
    _,sequence,activity=sequence_supervised_chunk(model,torch.from_numpy(pcm)[None].to(device),
        torch.from_numpy(prefix)[None].to(device) if len(prefix) else None)
    if sequence.shape!=(1,len(voice),40):raise ValueError('Changed sequence/weak-activity frame clock')
    with torch.backends.cudnn.flags(enabled=False):
        ctc=torch.nn.functional.ctc_loss(sequence.log_softmax(-1).transpose(0,1),torch.from_numpy(target).to(device),
            [sequence.shape[1]],[len(target)],reduction='sum',zero_infinity=False)/sequence.shape[1]
    mask=torch.from_numpy(known).to(device)
    activity_loss=torch.nn.functional.binary_cross_entropy_with_logits(activity[0,mask],torch.from_numpy(voice).to(device)[mask]) if known.any() else activity.sum()*0
    value=ctc+.1*activity_loss
    if not torch.isfinite(value):raise ValueError('Nonfinite real-mixture supervision')
    decoded=sequence[0].detach().argmax(-1)
    prediction=[v for v in torch.unique_consecutive(decoded).cpu().tolist() if v]
    negative=known&(voice==0)
    return value,{'phones':len(target),'errors':edit_distance(prediction,target.tolist()),
        'ctc':float(ctc.detach()),'voice':float(activity_loss.detach()),'blank_fraction':float((decoded==0).float().mean()),
        'weak_negative_frames':int(negative.sum()),
        'weak_negative_voice_false':int(((activity[0].detach().sigmoid().cpu().numpy()>=.6)&negative).sum())}


def fit(args):
    if time()>=args.deadline:raise TimeoutError('Work-period deadline')
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    nus=NusCorpus(args.corpus,args.audit);music=Backgrounds(args.backgrounds)
    mixtures=MusdbCorpus(args.mixtures,args.review)
    train,rejected_train=phone_rows(mixtures.records['train'])
    raw_valid=mixtures.records['valid']
    raw_valid=[raw_valid[i] for i in np.linspace(0,len(raw_valid)-1,min(160,len(raw_valid)),dtype=int)]
    valid,rejected_valid=phone_rows(raw_valid);dense_valid=nus.fixed_validation()
    if not train or not valid or not any(r['targets'] for r in valid):raise ValueError('Need complete human-word train/dev')
    frames=sum((r['right']-r['left']-400)//320+1 for r in train)
    blank_prior=float(np.clip(1-sum(len(r['targets']) for r in train)/frames,.5,.98))
    # Freeze own parent before reading weights. A resumed run uses its original.
    args.output.mkdir(parents=True,exist_ok=True);parent_path=args.output/'parent.pt'
    if not parent_path.exists():shutil.copyfile(args.parent,parent_path)
    if sha256(args.parent)!=sha256(parent_path):raise ValueError('Parent changed after snapshot')
    parent=torch.load(parent_path,map_location='cpu',weights_only=False)
    old=parent['contract']
    if (old['architecture']!='mel_phone_frame_ce' or old['initialization']!='scratch'
            or old['prepared_manifest_sha256']!=nus.manifest_sha256 or old['activity_audit_sha256']!=nus.audit_sha256
            or old['class_counts']!=nus.class_counts().tolist()):raise ValueError('Require own hash-matched scratch phone parent')
    sources={name:sha256(HERE/name) for name in ('train_phone_sequence.py','phone_sequence.py','phone_sequence_corpus.py',
        'phone_alignment.py','phone_background.py','train_phone_ce.py','phone_model.py','nus48e.py','nus48e_corpus.py',
        'musdb_corpus.py','prepare_musdb.py','corpus.py','mel_model.py','incremental_model.py','model.py','data.py','train.py')}
    for name in ('phone_model.py','nus48e.py','mel_model.py','incremental_model.py','model.py'):
        if old['sources'][name]!=sources[name]:raise ValueError('Parent acoustic implementation changed')
    contract={'architecture':'mel_phone_frame_ce_sequence','initialization':'continued_own_scratch',
        'initialization_scope':'own fully scratch-initialized dense parent; new sequence blank fresh, no outside acoustic weights/features',
        'parent_sha256':sha256(parent_path),'parent_step':parent['step'],'parent_contract':old,'sources':sources,
        'nus_manifest_sha256':nus.manifest_sha256,'audit_sha256':nus.audit_sha256,
        'mixture_manifest_sha256':sha256(args.mixtures/'manifest.json'),'review_sha256':sha256(args.review),
        'background_manifest_sha256':music.hash,'accepted_backgrounds':len(music.clips),
        'train_rows_sha256':row_hash(train),'valid_rows_sha256':row_hash(valid),
        'dense_validation_sha256':row_hash(dense_valid),'class_weights':class_weights(nus.class_counts()).tolist(),
        'seed':args.seed,'steps':args.steps,'lr':args.lr,'warmup':100,'microbatch':4,'prime_seconds':8.,
        'dense_output0':'human_annotated_silence','sequence_output0':'separate_learned_CTC_blank',
        'sequence_labels':'blank + same39canonical sounds; word pronunciations are linguistic conversion, not timed phone gold',
        'blank_initial_prior':blank_prior,'voice_weight':.1,'optimizer':'new AdamW moments,weight_decay.01,clip5',
        'CTC_normalization':'sum negative log likelihood / output frames for both text and gaps; avoids disproportionately weighting long few-phone vocalizations',
        'training_policy':'equal weights: NUS clean CE,NUS overlay CE at random+5/0/-5dB,two independent uniform MUSDB mixture CTC sections',
        'validation_policy':'fixed88clean CE + fixed160author sections after phonetic feasibility; mean of dense CE and mean sequence loss selects best',
        'limits':'data/objective adaptation, not pure initialization/scaling ablation; coarse author sections are not sung-line gold; no test data'}
    contract=canonical_contract(contract);external=None;external_best=None;external_run=None
    if args.resume_from:
        # A declared fork preserves the original run and original trainer. No
        # blanket source bypass: all data/model/loss sources must still match.
        if args.preflight:raise ValueError('Resume fork is for measured training, not preflight')
        for source,name in ((args.resume_from,'resume-state.pt'),(args.resume_from.parent/'best.pt','resume-best.pt'),
                (args.resume_from.parent/'run.json','resume-run.json'),
                (args.resume_from.parent/'source/train_phone_sequence.py','resume-trainer.py')):
            target=args.output/name
            if not target.exists():shutil.copyfile(source,target)
            if sha256(target)!=sha256(source):raise ValueError('Frozen resume source changed: '+name)
        external=torch.load(args.output/'resume-state.pt',map_location='cpu',weights_only=False)
        external_best=torch.load(args.output/'resume-best.pt',map_location='cpu',weights_only=False)
        external_run=json.loads((args.output/'resume-run.json').read_text())
        previous=external['contract'];old_trainer=sha256(args.output/'resume-trainer.py')
        validate_repair_fork(previous,contract,old_trainer)
        if (external_run['status'] not in ('checkpointed_budget_stop','complete') or external_run['step']!=external['step']
                or canonical_contract(previous)!=external_run['contract']
                or canonical_contract(external_best['contract'])!=external_run['contract']
                or external_best['best']!=external['best']):raise ValueError('Resume state/run/best do not agree')
        contract['resume_fork']={'checkpoint_sha256':sha256(args.output/'resume-state.pt'),
            'best_sha256':sha256(args.output/'resume-best.pt'),'run_sha256':sha256(args.output/'resume-run.json'),
            'original_trainer_sha256':old_trainer,
            'reason':'Preserve original250update run; canonicalize tuple/list contract comparison. Same model/data/loss/optimizer/RNG/schedule.'}
    latest=args.output/'latest.pt';runpath=args.output/'run.json'
    if runpath.exists():
        run=json.loads(runpath.read_text())
        if canonical_contract(run['contract'])!=contract:raise ValueError('Changed own sequence adaptation contract')
        if run['status']=='complete':raise FileExistsError('Completed attempt immutable')
    else:
        source=args.output/'source';source.mkdir()
        for name in sources:shutil.copyfile(HERE/name,source/name)
        atomic_json(args.output/'train-phonetic-rows.json',train);atomic_json(args.output/'dev-phonetic-rows.json',valid)
        run={'schema':1,'status':'preparing','started_at':utc_now(),'contract':contract,'history':external_run['history'] if external_run else [],
            'train_mixture_sections':len(train),'train_mixture_songs':len({r['id'] for r in train}),
            'dev_mixture_sections':len(valid),'rejected_train':rejected_train,'rejected_valid':rejected_valid,
            'meaning':'own scratch-lineage real-mixture sequence adaptation; not feature success or outside pretrained initialization'}
        atomic_json(runpath,run)
    device='cpu' if args.preflight else 'cuda';model=PhoneSequenceAcoustic(args.seed).to(device)
    model.initialize_parent(parent['model'],blank_prior);del parent
    weights=torch.tensor(contract['class_weights'],device=device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    rng=random.Random(args.seed);noise_rng=random.Random(args.seed+991);augmented=AugmentedCorpus(nus,music,noise_rng)
    step=0;elapsed=0.;best=float('inf')
    resuming=latest.exists() or external is not None
    if resuming:
        state=torch.load(latest,map_location='cpu',weights_only=False) if latest.exists() else external
        if latest.exists() and canonical_contract(state['contract'])!=contract:raise ValueError('Resume contract differs')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        step,best,elapsed=state['step'],state['best'],state['elapsed'];rng.setstate(state['rng']);noise_rng.setstate(state['noise_rng'])
        torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state(state['cuda_rng'])
        run['history']=[r for r in run['history'] if r['step']<=step];del state
        if external_best is not None and not (args.output/'best.pt').exists():
            torch.save({**external_best,'contract':contract},args.output/'best.pt')
    del external,external_best
    started=perf_counter()
    def update():
        model.train();optimizer.zero_grad(set_to_none=True);values=[];examples=[]
        for index in range(2):
            augmented.snr_db=None if index==0 else noise_rng.choice([5.,0.,-5.])
            record=choose_record(nus,rng)
            value,_=cropped_loss(model,augmented,record,weights,device)
            (value/4).backward();values.append(float(value.detach()))
            examples.append({'source':'human_frame_CE','record':record,'overlay_db':augmented.snr_db})
        for index in range(2):
            record=rng.choice(train);value,detail=mixture_loss(model,mixtures,record,device)
            (value/4).backward();values.append(float(value.detach()))
            examples.append({'source':'human_word_CTC','id':record['id'],'line':record['line'],'detail':detail})
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5)
        if not torch.isfinite(norm):raise ValueError('Nonfinite sequence-adaptation gradients')
        optimizer.step();return values,float(norm),examples
    if args.preflight:
        values,norm,examples=update();run.update(status='complete',mode='four_example_CPU_gradient_preflight_ONLY',
            losses=values,gradient_norm=norm,examples=examples,elapsed_seconds=perf_counter()-started)
        atomic_json(runpath,run);print(json.dumps({k:run[k] for k in ('status','mode','losses','gradient_norm','elapsed_seconds')}),flush=True);return
    torch.cuda.reset_peak_memory_stats()
    def save(path):
        temporary=path.with_suffix('.tmp')
        torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'step':step,'best':best,
            'rng':rng.getstate(),'noise_rng':noise_rng.getstate(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),
            'elapsed':elapsed+perf_counter()-started,'contract':contract},temporary);temporary.replace(path)
    def validate():
        model.eval();dense=[];seq=[];details=[];confusion=np.zeros((40,40),dtype=np.int64)
        with torch.inference_mode():
            for record in dense_valid:
                value,detail=cropped_loss(model,nus,record,weights,device,measure=True)
                dense.append(float(value));confusion+=detail['confusion']
            for record in valid:
                value,detail=mixture_loss(model,mixtures,record,device);seq.append(float(value));details.append(detail)
        return {'loss':float((np.mean(dense)+np.mean(seq))/2),'dense_clean_loss':float(np.mean(dense)),
            'dense_clean_voiced_phone_accuracy':float(confusion.diagonal()[1:].sum()/max(1,confusion[1:].sum())),
            'mixture_sequence_loss':float(np.mean(seq)),
            'mixture_phone_error_rate':sum(r['errors'] for r in details)/max(1,sum(r['phones'] for r in details)),
            'weak_negative_voice_false_rate':sum(r['weak_negative_voice_false'] for r in details)/max(1,sum(r['weak_negative_frames'] for r in details)),
            'mixture_blank_fraction':float(np.mean([r['blank_fraction'] for r in details]))}
    if resuming and not latest.exists():save(latest)
    if not resuming:
        scores=validate();best=scores['loss'];run['history'].append({'step':0,'validation':scores,'elapsed_seconds':perf_counter()-started})
        save(args.output/'best.pt');save(latest)
    run.update(status='running',pid=os.getpid(),parameters=sum(p.numel() for p in model.parameters()));atomic_json(runpath,run)
    while step<args.steps:
        reason='request' if (args.output/'stop-request.json').exists() else 'pilot_review' if args.stop_after and step>=args.stop_after else 'deadline' if time()>=args.deadline else 'time' if elapsed+perf_counter()-started>=args.max_seconds else 'storage' if shutil.disk_usage(args.output).free<5*1024**3 else None
        if reason:run.update(status='checkpointed_budget_stop',stop_reason=reason);break
        for group in optimizer.param_groups:group['lr']=learning_rate(step,args.steps,args.lr)
        values,norm,examples=update();step+=1
        if step%args.eval_every==0 or step==args.steps:
            scores=validate();run['history'].append({'step':step,'validation':scores,'last_train_losses':values,
                'last_train_examples':examples,'gradient_norm':norm,'learning_rate':optimizer.param_groups[0]['lr'],'elapsed_seconds':elapsed+perf_counter()-started})
            if scores['loss']<best:best=scores['loss'];save(args.output/'best.pt')
            save(latest);atomic_json(runpath,run);print(json.dumps(run['history'][-1]),flush=True)
    save(latest);run.update(status='complete' if step==args.steps else run['status'],step=step,finished_at=utc_now(),
        elapsed_seconds=elapsed+perf_counter()-started,peak_gpu_bytes=torch.cuda.max_memory_allocated(),latest_sha256=sha256(latest))
    atomic_json(runpath,run);print(json.dumps({k:run[k] for k in ('status','step','elapsed_seconds','peak_gpu_bytes')}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('parent','corpus','audit','backgrounds','mixtures','review','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--seed',type=int,default=0);parser.add_argument('--steps',type=int,default=3000)
    parser.add_argument('--eval-every',type=int,default=250);parser.add_argument('--lr',type=float,default=.0001)
    parser.add_argument('--max-seconds',type=int,default=2400);parser.add_argument('--deadline',type=float,required=True)
    parser.add_argument('--stop-after',type=int,default=0,help='Checkpoint for early review; 0continues, does not alter scheduled total updates')
    parser.add_argument('--resume-from',type=Path,help='Explicit preserved-run fork for the tuple/list serialization repair')
    parser.add_argument('--preflight',action='store_true');args=parser.parse_args()
    if args.steps<=100 or min(args.eval_every,args.max_seconds)<1 or args.stop_after<0 or time()>=args.deadline:parser.error('Invalid bounded adaptation options')
    learning_rate(0,args.steps,args.lr)
    if args.preflight:fit(args)
    else:
        with process_lock(ROOT/'experiments/streaming-alignment/results/gpu.lock'):fit(args)
