"""Same-data dense-phone scratch/full-pretraining comparison, native40ms grid.

Independent from the primary own CNN/GRU pilot. Human original sung phones,
same overlay profiles/RNG/objective/architecture/LRs in both arms. Fixed official
speech normalization constants are shared and disclosed; scratch learns every
acoustic weight from fresh initialization. No test data or pseudo phone labels.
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
from phone_background import Backgrounds
from emformer_phone import EmformerPhoneAcoustic
from emformer_phone_data import EmformerPhoneData,phone_forward
from train_phone_ce import class_weights,choose_record,learning_rate
from recovery import process_lock,utc_now


def choose_native(corpus,data,rng):
    for _ in range(100):
        record=choose_record(corpus,rng)
        try:data.example(record)
        except ValueError:continue
        return record
    raise ValueError('No native-grid crop with real right context')


def fit(args):
    if time()>=args.deadline:raise TimeoutError('Work-period deadline')
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    corpus=NusCorpus(args.corpus,args.audit);data=EmformerPhoneData(corpus);music=Backgrounds(args.backgrounds)
    valid,rejected=data.eligible(corpus.fixed_validation());counts=corpus.class_counts();weight_values=class_weights(counts)
    from phone_sequence_corpus import row_hash
    sources={name:sha256(HERE/name) for name in ('train_emformer_phone.py','emformer_phone.py','emformer_phone_data.py',
        'emformer_model.py','emformer_supervision.py','phone_background.py','nus48e.py','nus48e_corpus.py',
        'train_phone_ce.py','phone_sequence_corpus.py','phone_alignment.py','data.py','model.py','mel_model.py','incremental_model.py','phone_model.py')}
    contract=json.loads(json.dumps({'architecture':'emformer_dense_phone','initialization':args.initialization,'seed':args.seed,
        'initialization_scope':'all learned acoustic encoder/phone/activity weights fresh' if args.initialization=='scratch' else 'full cached official speech encoder, fresh phone/activity heads',
        'feature_normalization':'fixed cached LibriSpeech global mean/invstddev identical in both arms; not fitted on dev/test, no learned pretrained frontend on scratch arm',
        'asset_receipt_sha256':sha256(HERE/'.models/emformer-v1/receipt.json'),'sources':sources,
        'prepared_manifest_sha256':corpus.manifest_sha256,'activity_audit_sha256':corpus.audit_sha256,
        'background_manifest_sha256':music.hash,'accepted_backgrounds':len(music.clips),'profiles':[None,5.,0.,-5.],
        'class_counts':counts.tolist(),'class_weights':weight_values.tolist(),'native_frame_seconds':.04,
        'labels':corpus.manifest['classes'],'output0_semantics':'human_silence_NOT_CTC_blank',
        'native_targets':'original manually labeled sung intervals directly sampled at40ms encoder centers; ambiguities unknown',
        'dev_rows_sha256':row_hash(valid),'dev_native_context_rejects':rejected,
        'steps':args.steps,'encoder_lr':args.encoder_lr,'head_lr':args.head_lr,'warmup_updates':100,'microbatch':4,
        'context_seconds':8.,'prefix_gradients':True,'real_right_context':True,
        'loss':'same inverse-sqrt train-frequency weighted CE +.1human voicing BCE; no weak studio proxy in this clean/overlay supplement',
        'selection':'minimum native-grid clean dev loss; not a highlighting criterion',
        'paired_scope':'same native architecture, data/RNG/profiles/heads/optimizer/LRs; learned encoder initialization only differs',
        'limits':'NUS singer-held-out dev/compositions overlap, small clean corpus with synthetic overlays; not natural mixtures or final test; not matched architecture to own2M CNN/GRU'}))
    args.output.mkdir(parents=True,exist_ok=True);runpath=args.output/'run.json';latest=args.output/'latest.pt'
    if runpath.exists():
        run=json.loads(runpath.read_text())
        if run['contract']!=contract:raise ValueError('Changed comparable phone encoder contract')
        if run['status']=='complete':raise FileExistsError('Completed comparison arm immutable')
    else:
        source=args.output/'source';source.mkdir()
        for name in sources:shutil.copyfile(HERE/name,source/name)
        run={'schema':1,'status':'preparing','started_at':utc_now(),'contract':contract,'history':[],
            'train_recordings':len(corpus.splits['train']),'dev_recordings':len(corpus.splits['valid']),
            'dev_native_crops':len(valid),'meaning':'secondary full streaming-encoder phone comparison; no first-listen success claim'}
        atomic_json(runpath,run)
    device='cpu' if args.preflight else 'cuda';model=EmformerPhoneAcoustic(seed=args.seed,initialization=args.initialization).to(device)
    weights=torch.from_numpy(weight_values).to(device)
    optimizer=torch.optim.AdamW([{'params':model.encoder.parameters(),'lr':args.encoder_lr},
        {'params':list(model.ctc.parameters())+list(model.voice.parameters()),'lr':args.head_lr}],weight_decay=.01)
    rng=random.Random(args.seed);noise_rng=random.Random(args.seed+991);step=0;best=float('inf');elapsed=0.;resuming=latest.exists()
    if resuming:
        state=torch.load(latest,map_location='cpu',weights_only=False)
        if state['contract']!=contract:raise ValueError('Saved phone-encoder state differs')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);step,best,elapsed=state['step'],state['best'],state['elapsed']
        rng.setstate(state['rng']);noise_rng.setstate(state['noise_rng']);torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state(state['cuda_rng'])
        run['history']=[r for r in run['history'] if r['step']<=step];del state
    started=perf_counter()
    def update():
        model.train();optimizer.zero_grad(set_to_none=True);values=[];examples=[]
        for profile in contract['profiles']:
            record=choose_native(corpus,data,rng)
            value,detail=phone_forward(model,data,record,weights,device,music,noise_rng,profile)
            (value/4).backward();values.append(float(value.detach()));examples.append({'record':record,'profile':profile,
                'known_native_frames':int(detail['confusion'].sum()),'input_scope':'original mixture-free sung voice plus declared no-singing music overlays'})
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5)
        if not torch.isfinite(norm):raise ValueError('Nonfinite native-phone encoder gradients')
        optimizer.step();return values,float(norm),examples
    if args.preflight:
        values,norm,examples=update();run.update(status='complete',mode='CPU4example_gradient_check_ONLY',losses=values,
            gradient_norm=norm,examples=examples,elapsed_seconds=perf_counter()-started,parameters=sum(p.numel() for p in model.parameters()))
        atomic_json(runpath,run);print(json.dumps({k:run[k] for k in ('status','mode','losses','gradient_norm','elapsed_seconds','parameters')}),flush=True);return
    torch.cuda.reset_peak_memory_stats()
    def save(path):
        temporary=path.with_suffix('.tmp');torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'step':step,'best':best,
            'rng':rng.getstate(),'noise_rng':noise_rng.getstate(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),
            'elapsed':elapsed+perf_counter()-started,'contract':contract},temporary);temporary.replace(path)
    def validate():
        model.eval();values=[];matrix=np.zeros((40,40),dtype=np.int64)
        with torch.inference_mode():
            for record in valid:
                value,detail=phone_forward(model,data,record,weights,device);values.append(float(value));matrix+=detail['confusion']
        support=matrix.sum(1);correct=matrix.diagonal()
        return {'loss':float(np.mean(values)),'frame_accuracy':float(correct.sum()/max(1,support.sum())),
            'voiced_phone_accuracy':float(correct[1:].sum()/max(1,support[1:].sum())),
            'silence_false_phone_rate':float((support[0]-correct[0])/max(1,support[0])),
            'known_native_frames':int(support.sum()),'class_support':support.tolist(),'class_correct':correct.tolist()}
    if not resuming:
        scores=validate();best=scores['loss'];run['history'].append({'step':0,'validation':scores,'elapsed_seconds':perf_counter()-started})
        save(args.output/'best.pt');save(latest)
    for key in ('finished_at','step','elapsed_seconds','stop_reason','peak_gpu_bytes','latest_sha256'):run.pop(key,None)
    run.update(status='running',pid=os.getpid(),parameters=sum(p.numel() for p in model.parameters()));atomic_json(runpath,run)
    while step<args.steps:
        reason='request' if (args.output/'stop-request.json').exists() else 'review' if args.stop_after and step>=args.stop_after else 'deadline' if time()>=args.deadline else 'time' if elapsed+perf_counter()-started>=args.max_seconds else 'storage' if shutil.disk_usage(args.output).free<5*1024**3 else None
        if reason:run.update(status='checkpointed_budget_stop',stop_reason=reason);break
        for group,base in zip(optimizer.param_groups,(args.encoder_lr,args.head_lr)):group['lr']=learning_rate(step,args.steps,base)
        values,norm,examples=update();step+=1
        if step%args.eval_every==0 or step==args.steps:
            scores=validate();run['history'].append({'step':step,'validation':scores,'last_train_losses':values,'last_train_examples':examples,
                'gradient_norm':norm,'learning_rates':[r['lr'] for r in optimizer.param_groups],'elapsed_seconds':elapsed+perf_counter()-started})
            if scores['loss']<best:best=scores['loss'];save(args.output/'best.pt')
            save(latest);atomic_json(runpath,run);print(json.dumps(run['history'][-1]),flush=True)
    save(latest);run.update(status='complete' if step==args.steps else run['status'],step=step,finished_at=utc_now(),
        elapsed_seconds=elapsed+perf_counter()-started,peak_gpu_bytes=torch.cuda.max_memory_allocated(),latest_sha256=sha256(latest))
    atomic_json(runpath,run);print(json.dumps({k:run[k] for k in ('status','step','elapsed_seconds','peak_gpu_bytes')}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('corpus','audit','backgrounds','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--initialization',choices=('scratch','pretrained'),required=True);parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--steps',type=int,default=2000);parser.add_argument('--eval-every',type=int,default=100)
    parser.add_argument('--stop-after',type=int,default=100);parser.add_argument('--encoder-lr',type=float,default=.0001)
    parser.add_argument('--head-lr',type=float,default=.001);parser.add_argument('--max-seconds',type=int,default=2400)
    parser.add_argument('--deadline',type=float,required=True);parser.add_argument('--preflight',action='store_true');args=parser.parse_args()
    if args.steps<=100 or min(args.eval_every,args.max_seconds)<1 or args.stop_after<0:parser.error('Invalid comparison budget')
    for base in (args.encoder_lr,args.head_lr):learning_rate(0,args.steps,base)
    if args.preflight:fit(args)
    else:
        with process_lock(ROOT/'experiments/streaming-alignment/results/gpu.lock'):fit(args)
