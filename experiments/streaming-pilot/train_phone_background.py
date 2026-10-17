"""Paired fresh phone learning with human no-singing instrumental overlays.

Same initial model, four original NUS crops/RNG per update, objective, LR and dev
selector as train_phone_ce.py. Separate augmentation RNG changes only training
PCM, keeping manual phone labels and clocks. No original trainer source edits.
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
from nus48e import CLASSES
from nus48e_corpus import NusCorpus
from phone_model import PhoneAcoustic
from phone_background import Backgrounds,AugmentedCorpus
from train_phone_ce import learning_rate,class_weights,choose_record,cropped_loss
from recovery import process_lock,utc_now


def fit(args):
    if time()>=args.deadline:raise TimeoutError('Work-period deadline')
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    corpus=NusCorpus(args.corpus,args.audit);valid=corpus.fixed_validation();counts=corpus.class_counts();weight_values=class_weights(counts)
    backgrounds=Backgrounds(args.backgrounds);augmentation_rng=random.Random(args.seed+991)
    augmented=AugmentedCorpus(corpus,backgrounds,augmentation_rng)
    sources={name:sha256(HERE/name) for name in ('train_phone_background.py','phone_background.py','train_phone_ce.py','phone_model.py','nus48e.py','nus48e_corpus.py',
        'mel_model.py','incremental_model.py','model.py','data.py')}
    contract={'architecture':'mel_phone_frame_ce','initialization':'scratch','seed':args.seed,
        'initialization_scope':'all learned acoustic weights fresh; no previous character model or external pretrained features',
        'sources':sources,'prepared_manifest_sha256':corpus.manifest_sha256,'activity_audit_sha256':corpus.audit_sha256,
        'labels':CLASSES,'output0_semantics':'annotated_silence_NOT_CTC_blank','loss':'train-frequency inverse-sqrt weighted phone CE +.1voice BCE on known manual frames',
        'class_counts':counts.tolist(),'class_weights':weight_values.tolist(),'context_priming_seconds':8.,'crop_frames':200,
        'frames_per_second':50,'microbatch':4,'steps':args.steps,'base_lr':args.lr,'warmup_updates':100,
        'selection':'minimum balanced development loss; not a highlighting acceptance criterion',
        'training_PCM_policy':'microbatch0original,1/2/3overlay human no-singing training music at+5/0/-5dB relative to max(clean crop RMS,.015); unchanged original phone targets',
        'background_manifest_sha256':backgrounds.hash,'augmentation_seed':args.seed+991,'background_db_profile':[None,5.,0.,-5.],
        'background_relative_vocal_RMS_cap':.02,'accepted_background_clips':len(backgrounds.clips),'excluded_background_clips':backgrounds.excluded,
        'paired_control':'nus-phone-ce-scratch-v1; same fresh weights/crops/RNG/objective/LR/dev selector; only training PCM altered',
        'split_scope':'singer-held-out development, compositions overlap; independent MUSDB final test remains sealed'}
    if (args.output/'run.json').exists():
        run=json.loads((args.output/'run.json').read_text())
        if run['contract']!=contract:raise ValueError('Changed phonetic fit contract')
        if run['status']=='complete':raise FileExistsError('Completed fit immutable')
    else:
        args.output.mkdir(parents=True,exist_ok=False);source=args.output/'source';source.mkdir()
        for name in sources:shutil.copyfile(HERE/name,source/name)
        run={'schema':1,'status':'preparing','started_at':utc_now(),'contract':contract,'history':[],
            'train_recordings':len(corpus.splits['train']),'dev_recordings':len(corpus.splits['valid']),
            'train_singers':len({corpus.songs[i]['row']['singer'] for i in corpus.splits['train']}),
            'dev_singers':len({corpus.songs[i]['row']['singer'] for i in corpus.splits['valid']}),
            'excluded_recordings':corpus.excluded,'validation_crops':len(valid),
            'meaning':'own scratch paired instrumental-overlay phone baseline; classification alone is not first-listen lyric quality'}
        atomic_json(args.output/'run.json',run)
    model=PhoneAcoustic(args.seed).cuda();weights=torch.from_numpy(weight_values).cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01);rng=random.Random(args.seed)
    step=0;elapsed=0.;best=float('inf');latest=args.output/'latest.pt'
    if latest.exists():
        state=torch.load(latest,map_location='cpu',weights_only=False)
        if state['contract']!=contract:raise ValueError('Checkpoint contract changed')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        step,best,elapsed=state['step'],state['best'],state['elapsed'];rng.setstate(state['rng'])
        torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state(state['cuda_rng'])
        # Augmentation has its own RNG and never consumes the paired crop RNG.
        augmentation_rng.setstate(state['augmentation_rng']);del state
        run['history']=[r for r in run['history'] if r['step']<=step]
    started=perf_counter();torch.cuda.reset_peak_memory_stats()
    def save(path):
        temporary=path.with_suffix('.tmp')
        torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'step':step,'best':best,
            'rng':rng.getstate(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),
            'augmentation_rng':augmentation_rng.getstate(),
            'elapsed':elapsed+perf_counter()-started,'contract':contract},temporary);temporary.replace(path)
    def validate():
        model.eval();values=[];matrix=np.zeros((40,40),dtype=np.int64);raw=frames=0;voices=[]
        with torch.inference_mode():
            for record in valid:
                loss,detail=cropped_loss(model,corpus,record,weights,measure=True)
                values.append(float(loss));matrix+=detail['confusion'];raw+=detail['raw_ce_sum'];frames+=detail['known_frames'];voices.append(detail['voice_loss'])
        supports=matrix.sum(1);correct=np.diag(matrix);present=supports>0
        return {'loss':float(np.mean(values)),'unweighted_CE':raw/frames,'frame_accuracy':float(correct.sum()/frames),
            'macro_accuracy_supported_classes':float(np.mean(correct[present]/supports[present])),
            'voiced_phone_accuracy':float(correct[1:].sum()/max(1,supports[1:].sum())),
            'silence_false_phone_rate':float((matrix[0].sum()-matrix[0,0])/max(1,matrix[0].sum())),
            'voice_loss':float(np.mean(voices)),'known_frames':frames,'class_support':supports.tolist(),'class_correct':correct.tolist()}
    if not latest.exists():
        scores=validate();best=scores['loss'];run['history'].append({'step':0,'validation':scores,'elapsed_seconds':perf_counter()-started})
        save(args.output/'best.pt');save(latest)
    run.update(status='running',pid=os.getpid(),parameters=sum(p.numel() for p in model.parameters()));atomic_json(args.output/'run.json',run)
    train_sum=0.;train_batches=0
    while step<args.steps:
        reason='request' if (args.output/'stop-request.json').exists() else 'deadline' if time()>=args.deadline else 'time' if elapsed+perf_counter()-started>=args.max_seconds else 'storage' if shutil.disk_usage(args.output).free<5*1024**3 else None
        if reason:run.update(status='checkpointed_budget_stop',stop_reason=reason);break
        model.train();optimizer.zero_grad(set_to_none=True)
        for group in optimizer.param_groups:group['lr']=learning_rate(step,args.steps,args.lr)
        losses=[]
        for index in range(4):
            augmented.snr_db=contract['background_db_profile'][index]
            loss,_=cropped_loss(model,augmented,choose_record(corpus,rng),weights);(loss/4).backward();losses.append(loss.detach())
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5)
        if not torch.isfinite(norm):raise ValueError('Nonfinite gradients')
        optimizer.step();step+=1;train_sum+=float(torch.stack(losses).mean());train_batches+=1
        if step%args.eval_every==0 or step==args.steps:
            scores=validate();run['history'].append({'step':step,'validation':scores,'train_loss':train_sum/train_batches,
                'elapsed_seconds':elapsed+perf_counter()-started,'learning_rate':optimizer.param_groups[0]['lr'],'gradient_norm':float(norm)})
            train_sum=0.;train_batches=0
            if scores['loss']<best:best=scores['loss'];save(args.output/'best.pt')
            save(latest);atomic_json(args.output/'run.json',run)
            print(json.dumps({'step':step,'validation_loss':scores['loss'],'frame_accuracy':scores['frame_accuracy'],
                'voiced_phone_accuracy':scores['voiced_phone_accuracy'],'elapsed_seconds':run['history'][-1]['elapsed_seconds']}),flush=True)
    save(latest);run.update(status='complete' if step==args.steps else run['status'],step=step,finished_at=utc_now(),
        elapsed_seconds=elapsed+perf_counter()-started,peak_gpu_bytes=torch.cuda.max_memory_allocated(),latest_sha256=sha256(latest))
    atomic_json(args.output/'run.json',run);print(json.dumps({k:run[k] for k in ('status','step','elapsed_seconds','peak_gpu_bytes')}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus',type=Path,required=True);parser.add_argument('--audit',type=Path,required=True)
    parser.add_argument('--backgrounds',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--steps',type=int,default=4000);parser.add_argument('--eval-every',type=int,default=250)
    parser.add_argument('--lr',type=float,default=.0003);parser.add_argument('--max-seconds',type=int,default=2400)
    parser.add_argument('--deadline',type=float,required=True);args=parser.parse_args()
    if args.steps<=100 or min(args.eval_every,args.max_seconds)<1 or time()>=args.deadline:parser.error('Invalid bounded fit options')
    learning_rate(0,args.steps,args.lr)
    with process_lock(ROOT/'experiments/streaming-alignment/results/gpu.lock'):fit(args)
