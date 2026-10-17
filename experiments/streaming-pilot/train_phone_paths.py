"""Own dense-phone continuation with latent full paths through human words.

All acoustic weights descend from our fresh phone fit. No outside acoustic
features, timestamp teachers or pseudo-label files. Training-only human phone
durations fix the same graph used by runtime. All real mixture boundaries remain
coarse author sections. A latent path is optimized, never certified as gold.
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
from phone_model import PhoneAcoustic
from phone_sequence_corpus import mixture_example,row_hash
from phone_hmm_loss import dense_phone_path_loss
from phone_activity_anchor import dense_activity_loss
from train_phone_ce import choose_record,cropped_loss,learning_rate
from incremental_model import supervised_chunk
from recovery import process_lock,utc_now


INFERENCE_VALIDATION_TRAINER='1ca009e217b2fc315547279e5c1e194591fe2cd0686ebe8030c9499429f52fbd'


def validate_validation_fork(previous,current,old_trainer_hash):
    if old_trainer_hash!=INFERENCE_VALIDATION_TRAINER:raise ValueError('Unsupported validation-repair source')
    expected=json.loads(json.dumps(current));expected.pop('validation_grad_mode')
    expected['sources']['train_phone_paths.py']=old_trainer_hash
    if previous!=expected:raise ValueError('Validation repair changes training/data/schedule contract')


def path_loss(model,corpus,record,statistics,weights,device,voice_anchor=0.):
    pcm,prefix,target,voice,known=mixture_example(corpus,record)
    dense,activity=supervised_chunk(model,torch.from_numpy(pcm)[None].to(device),
        torch.from_numpy(prefix)[None].to(device) if len(prefix) else None)
    if dense.shape!=(1,len(voice),40):raise ValueError('Changed real-mixture frame grid')
    alignment=dense_phone_path_loss(dense[0],target.tolist(),statistics['stay_probabilities'],weights)
    mask=torch.from_numpy(known).to(device)
    activity_loss=torch.nn.functional.binary_cross_entropy_with_logits(activity[0,mask],torch.from_numpy(voice).to(device)[mask]) if known.any() else activity.sum()*0
    anchor=dense_activity_loss(dense[0],torch.from_numpy(voice).to(device),mask,weights)
    result=alignment+.1*activity_loss+voice_anchor*anchor
    if not torch.isfinite(result):raise ValueError('Nonfinite dense-path supervision')
    negative=known&(voice==0)
    return result,{'dense_path_loss':float(alignment.detach()),'weak_activity_loss':float(activity_loss.detach()),'dense_activity_anchor':float(anchor.detach()),
        'weak_negative_frames':int(negative.sum()),'weak_negative_voice_false':int(((activity[0].detach().sigmoid().cpu().numpy()>=.6)&negative).sum())}


def fit(args):
    if time()>=args.deadline:raise TimeoutError('Work-period deadline')
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    args.output.mkdir(parents=True,exist_ok=True)
    for source,name in ((args.parent,'parent.pt'),(args.statistics,'statistics.json'),(args.train_rows,'train-rows.json'),(args.dev_rows,'dev-rows.json')):
        target=args.output/name
        if not target.exists():shutil.copyfile(source,target)
        if sha256(target)!=sha256(source):raise ValueError('Frozen source changed: '+name)
    parent=torch.load(args.output/'parent.pt',map_location='cpu',weights_only=False);old=parent['contract']
    if (old['architecture']!='mel_phone_frame_ce' or old['initialization']!='scratch'
            or 'adaptation_contract' in old):raise ValueError('Expected original own scratch frame-CE parent')
    nus=NusCorpus(args.corpus,args.audit);mus=MusdbCorpus(args.mixtures,args.review);music=Backgrounds(args.backgrounds)
    stats=json.loads((args.output/'statistics.json').read_text());train=json.loads((args.output/'train-rows.json').read_text());valid=json.loads((args.output/'dev-rows.json').read_text())
    dense_valid=nus.fixed_validation()
    if (nus.manifest_sha256!=old['prepared_manifest_sha256'] or nus.audit_sha256!=old['activity_audit_sha256']
            or stats['class_counts']!=old['class_counts'] or stats['class_weights']!=old['class_weights']
            or stats['prepared_manifest_sha256']!=nus.manifest_sha256 or stats['audit_sha256']!=nus.audit_sha256):raise ValueError('Phone source/statistics differs')
    if (not train or not valid or any(mus.songs[r['id']]['split']!=split for split,rows in (('train',train),('valid',valid)) for r in rows)):
        raise ValueError('Missing or crossed source split')
    # Do not accept edited pseudo-labels in place of human-source words. Every
    # row must bind exactly to an original eligible section and its text.
    from phone_sequence_corpus import phone_rows
    eligible,_=phone_rows(mus.records['train']);original=mus.records['valid']
    original=[original[i] for i in np.linspace(0,len(original)-1,min(160,len(original)),dtype=int)]
    expected_valid,_=phone_rows(original)
    if row_hash(eligible)!=row_hash(train) or row_hash(expected_valid)!=row_hash(valid):raise ValueError('Canonical human-source words/rows changed')
    sources={name:sha256(HERE/name) for name in ('train_phone_paths.py','phone_hmm_loss.py','phone_activity_anchor.py','phone_alignment.py',
        'phone_sequence_corpus.py','phone_background.py','phone_model.py','train_phone_ce.py','nus48e.py','nus48e_corpus.py',
        'musdb_corpus.py','prepare_musdb.py','corpus.py','mel_model.py','incremental_model.py','model.py','data.py')}
    for name in ('phone_model.py','nus48e.py','mel_model.py','incremental_model.py','model.py'):
        if sources[name]!=old['sources'][name]:raise ValueError('Parent acoustic implementation changed')
    contract=json.loads(json.dumps({**old,'sources':sources,'training_stage':'own scratch continuation: dense CE + human-word complete-path loss',
        'parent_sha256':sha256(args.output/'parent.pt'),'parent_step':parent['step'],'parent_contract':old,
        'statistics_sha256':sha256(args.output/'statistics.json'),'mixture_manifest_sha256':sha256(args.mixtures/'manifest.json'),
        'review_sha256':sha256(args.review),'background_manifest_sha256':music.hash,'accepted_backgrounds':len(music.clips),
        'train_rows_sha256':row_hash(train),'valid_rows_sha256':row_hash(valid),'dense_dev_rows_sha256':row_hash(dense_valid),
        'steps':args.steps,'base_lr':args.lr,'seed':args.seed,'microbatch':4,'warmup_updates':100,
        'dense_activity_anchor_weight':args.voice_anchor,
        'dense_activity_anchor_meaning':'extra BCE tying summed39corrected phone posteriors to same weak studio activity mask; no phone identities or timestamps generated',
        'initialization_scope':'all learned acoustic weights originate in own fresh initialization; continued parent, no external features/teachers',
        'loss':'half clean/overlaid manual NUS frame CE; half actual-mixture complete dense-phone HMM path NLL/frame; all weak activity weight.1',
        'new_optimizer':True,'model_output_semantics':'same40dense classes,0annotatedsilence; no CTC blank or sparse sequence head',
        'transition_policy':'fixed training-only geometric phone dwells, runtime topology; end at last phone or final silence',
        'selection':'minimum mean clean denseCE and real-mixture path loss; not product acceptance',
        'validation_grad_mode':'no_grad; avoids TorchScript cached-autodiff inference-tensor failure after resumed training',
        'limits':'new objective/data, not initialization/scaling comparison; canonical pronunciations and latent paths are not timed phone gold; no test data'}))
    external=None
    if args.resume_from:
        if args.preflight:raise ValueError('Validation repair fork requires actual saved training state')
        for origin,name in ((args.resume_from,'resume-state.pt'),(args.resume_from.parent/'best.pt','resume-best.pt'),
                            (args.resume_from.parent/'run.json','resume-run.json'),
                            (args.resume_from.parent/'source/train_phone_paths.py','resume-trainer.py')):
            target=args.output/name
            if not target.exists():shutil.copyfile(origin,target)
            if sha256(target)!=sha256(origin):raise ValueError('Preserved validation-repair source changed')
        external=torch.load(args.output/'resume-state.pt',map_location='cpu',weights_only=False)
        external_best=torch.load(args.output/'resume-best.pt',map_location='cpu',weights_only=False)
        old_trainer=sha256(args.output/'resume-trainer.py')
        validate_validation_fork(external['contract'],contract,old_trainer)
        if external_best['contract']!=external['contract'] or external_best['best']!=external['best']:raise ValueError('Incompatible selected best')
        contract['validation_repair_fork']={'source_checkpoint_sha256':sha256(args.output/'resume-state.pt'),
            'source_best_sha256':sha256(args.output/'resume-best.pt'),'source_run_sha256':sha256(args.output/'resume-run.json'),
            'source_step':external['step'],'old_trainer_sha256':old_trainer,
            'operation':'validation inference_mode→no_grad only; restore exact model/optimizer/RNG/schedule, no restart'}
    runpath=args.output/'run.json';latest=args.output/'latest.pt'
    if runpath.exists():
        run=json.loads(runpath.read_text())
        if run['contract']!=contract:raise ValueError('Changed dense-path contract')
        if run['status']=='complete':raise FileExistsError('Completed run immutable')
    else:
        source=args.output/'source';source.mkdir()
        for name in sources:shutil.copyfile(HERE/name,source/name)
        run={'schema':1,'status':'preparing','started_at':utc_now(),'contract':contract,'history':[],
            'train_sections':len(train),'dev_sections':len(valid),'meaning':'own scratch lineage latent dense-path learning, not first-listen quality'}
        if external:
            prior=json.loads((args.output/'resume-run.json').read_text())
            run['history']=[row for row in prior['history'] if row['step']<=external['step']]
            torch.save({**external_best,'contract':contract},args.output/'best.pt')
        atomic_json(runpath,run)
    device='cpu' if args.preflight else 'cuda';model=PhoneAcoustic(args.seed).to(device);model.load_state_dict(parent['model']);del parent
    weights=torch.tensor(old['class_weights'],device=device);optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    rng=random.Random(args.seed);noise_rng=random.Random(args.seed+991);aug=AugmentedCorpus(nus,music,noise_rng)
    step=0;best=float('inf');elapsed=0.;resuming=latest.exists() or external is not None
    if resuming:
        state=torch.load(latest,map_location='cpu',weights_only=False) if latest.exists() else external
        if latest.exists() and state['contract']!=contract:raise ValueError('Saved dense-path contract differs')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);step,best,elapsed=state['step'],state['best'],state['elapsed']
        rng.setstate(state['rng']);noise_rng.setstate(state['noise_rng']);torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state(state['cuda_rng'])
        run['history']=[r for r in run['history'] if r['step']<=step];del state
    if external is not None:del external,external_best
    started=perf_counter()
    def update():
        model.train();optimizer.zero_grad(set_to_none=True);values=[];details=[]
        for index in range(2):
            aug.snr_db=None if index==0 else noise_rng.choice([5.,0.,-5.]);record=choose_record(nus,rng)
            value,_=cropped_loss(model,aug,record,weights,device);(value/4).backward();values.append(float(value.detach()))
        for index in range(2):
            record=rng.choice(train);value,detail=path_loss(model,mus,record,stats,weights,device,args.voice_anchor)
            (value/4).backward();values.append(float(value.detach()));details.append({'id':record['id'],'line':record['line'],**detail})
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5)
        if not torch.isfinite(norm):raise ValueError('Nonfinite path gradients')
        optimizer.step();return values,float(norm),details
    if args.preflight:
        values,norm,details=update();run.update(status='complete',mode='four_example_CPU_gradient_preflight_ONLY',
            losses=values,preclip_gradient_norm=norm,examples=details,elapsed_seconds=perf_counter()-started)
        atomic_json(runpath,run);print(json.dumps({k:run[k] for k in ('status','mode','losses','preclip_gradient_norm','elapsed_seconds')}),flush=True);return
    torch.cuda.reset_peak_memory_stats()
    def save(path):
        temporary=path.with_suffix('.tmp');torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'step':step,'best':best,
            'rng':rng.getstate(),'noise_rng':noise_rng.getstate(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),
            'elapsed':elapsed+perf_counter()-started,'contract':contract},temporary);temporary.replace(path)
    def validate():
        model.eval();dense=[];path=[];matrix=np.zeros((40,40),dtype=np.int64);details=[]
        with torch.no_grad():
            for record in dense_valid:
                value,detail=cropped_loss(model,nus,record,weights,device,measure=True);dense.append(float(value));matrix+=detail['confusion']
            for record in valid:
                value,detail=path_loss(model,mus,record,stats,weights,device,args.voice_anchor);path.append(float(value));details.append(detail)
        return {'loss':float((np.mean(dense)+np.mean(path))/2),'dense_clean_loss':float(np.mean(dense)),
            'dense_clean_voiced_phone_accuracy':float(matrix.diagonal()[1:].sum()/max(1,matrix[1:].sum())),
            'mixture_path_loss':float(np.mean(path)),
            'unweighted_dense_path_loss':float(np.mean([r['dense_path_loss'] for r in details])),
            'dense_activity_anchor_BCE':float(np.mean([r['dense_activity_anchor'] for r in details])),
            'weak_negative_voice_false_rate':sum(r['weak_negative_voice_false'] for r in details)/max(1,sum(r['weak_negative_frames'] for r in details))}
    if not resuming:
        scores=validate();best=scores['loss'];run['history'].append({'step':0,'validation':scores,'elapsed_seconds':perf_counter()-started})
        save(args.output/'best.pt');save(latest)
    elif not latest.exists():
        save(args.output/'resumed-initial.pt');save(latest)
    for key in ('finished_at','step','elapsed_seconds','stop_reason','peak_gpu_bytes','latest_sha256'):run.pop(key,None)
    run.update(status='running',pid=os.getpid());atomic_json(runpath,run)
    while step<args.steps:
        reason='request' if (args.output/'stop-request.json').exists() else 'review' if args.stop_after and step>=args.stop_after else 'deadline' if time()>=args.deadline else 'time' if elapsed+perf_counter()-started>=args.max_seconds else 'storage' if shutil.disk_usage(args.output).free<5*1024**3 else None
        if reason:run.update(status='checkpointed_budget_stop',stop_reason=reason);break
        for group in optimizer.param_groups:group['lr']=learning_rate(step,args.steps,args.lr)
        values,norm,details=update();step+=1
        if step%args.eval_every==0 or step==args.steps:
            scores=validate();run['history'].append({'step':step,'validation':scores,'last_train_losses':values,
                'last_mixture_examples':details,'gradient_norm':norm,'elapsed_seconds':elapsed+perf_counter()-started})
            if scores['loss']<best:best=scores['loss'];save(args.output/'best.pt')
            save(latest);atomic_json(runpath,run);print(json.dumps(run['history'][-1]),flush=True)
    save(latest);run.update(status='complete' if step==args.steps else run['status'],step=step,finished_at=utc_now(),
        elapsed_seconds=elapsed+perf_counter()-started,peak_gpu_bytes=torch.cuda.max_memory_allocated(),latest_sha256=sha256(latest))
    atomic_json(runpath,run);print(json.dumps({k:run[k] for k in ('status','step','elapsed_seconds','peak_gpu_bytes')}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('parent','statistics','corpus','audit','backgrounds','mixtures','review','train-rows','dev-rows','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--seed',type=int,default=0);parser.add_argument('--steps',type=int,default=2000)
    parser.add_argument('--eval-every',type=int,default=100);parser.add_argument('--stop-after',type=int,default=100)
    parser.add_argument('--lr',type=float,default=.0001);parser.add_argument('--max-seconds',type=int,default=2400)
    parser.add_argument('--voice-anchor',type=float,default=0.,help='0preserves original dense-path objective;1ties sound occupancy to same weak studio activity target')
    parser.add_argument('--resume-from',type=Path,help='Explicit preserved-run fork for validation no_grad repair')
    parser.add_argument('--deadline',type=float,required=True);parser.add_argument('--preflight',action='store_true');args=parser.parse_args()
    if args.steps<=100 or min(args.eval_every,args.max_seconds)<1 or args.stop_after<0 or args.voice_anchor not in (0.,1.):parser.error('Invalid bounded path-fit options')
    learning_rate(0,args.steps,args.lr)
    if args.preflight:fit(args)
    else:
        with process_lock(ROOT/'experiments/streaming-alignment/results/gpu.lock'):fit(args)
