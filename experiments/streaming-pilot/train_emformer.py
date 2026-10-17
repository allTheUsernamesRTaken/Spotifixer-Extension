"""Bounded/resumable full streaming-encoder comparison on manual MUSDB sections.

Separate from the frozen scratch trainer. Same author words/activity proxy and
normalized CTC objective; different architecture,40ms grid and prefix gradients.
No test payloads or model-generated words. One process owns the GPU lock.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
from time import perf_counter,time
import numpy as np
import torch
from data import HERE,ROOT,atomic_json,sha256
from emformer_model import EmformerAcoustic
from emformer_supervision import eligible,forward_record,training_window
from incremental_model import initialize_blank_prior
from model import LABELS
from musdb_corpus import MusdbCorpus
from recovery import process_lock,utc_now
from train import edit_distance,save_model


def row_hash(rows):
    payload=[{key:row[key] for key in ('id','line','left','right','targets','label_status')} for row in rows]
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()


def fit(args):
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    corpus=MusdbCorpus(args.cohort,args.review)
    train,rejected_train=eligible(corpus,corpus.records['train'])
    # Preserve the old160 section identities before feasibility filtering.
    original=corpus.records['valid']
    valid=[original[i] for i in np.linspace(0,len(original)-1,min(args.validation_limit,len(original)),dtype=int)]
    valid,rejected_valid=eligible(corpus,valid)
    if args.song_limit is not None:
        ordered=sorted({r['id'] for r in train},key=lambda identity:hashlib.sha256(('musdb-scale-v1:'+corpus.songs[identity]['row']['title']).encode()).hexdigest())
        if not 1<=args.song_limit<=len(ordered):raise ValueError('Song limit outside available pool')
        chosen=set(ordered[:args.song_limit]);train=[r for r in train if r['id'] in chosen]
    if args.mode=='runtime':
        train=[next(r for r in train if r['targets'] and r['left']>8*16000)];valid=train
    sources={name:sha256(HERE/name) for name in ('train_emformer.py','emformer_model.py','emformer_supervision.py',
                'train.py','incremental_model.py','model.py','musdb_corpus.py','data.py','prepare_musdb.py')}
    assets=HERE/'.models/emformer-v1/receipt.json'
    frames=sum(training_window(r,round(corpus.songs[r['id']]['row']['duration_seconds']*16000))['last']-
               training_window(r,round(corpus.songs[r['id']]['row']['duration_seconds']*16000))['first'] for r in train)
    prior=min(.98,max(.5,1-sum(len(r['targets']) for r in train)/frames))
    contract={'architecture':'emformer','source':'musdb','mode':args.mode,'initialization':args.initialization,
              'initialization_scope':'full official speech encoder; fresh CTC/activity heads' if args.initialization=='pretrained' else 'fresh encoder/heads; fixed LibriSpeech feature normalization shared with pretrained control',
              'seed':args.seed,'sources':sources,'asset_receipt_sha256':sha256(assets),
              'selection_sha256':sha256(args.cohort/'manifest.json'),'review_sha256':sha256(args.review),
              'train_examples_sha256':row_hash(train),'valid_examples_sha256':row_hash(valid),
              'context_priming_seconds':8.,'prefix_gradients':True,'output_frame_seconds':.04,
              'encoder_lr':args.encoder_lr,'head_lr':args.head_lr,'warmup_updates':args.warmup,
              'steps':args.steps,'microbatch':args.microbatch,'song_limit':args.song_limit,
              'labels':LABELS,'blank_initialization_prior':prior,'weight_decay':.01,'gradient_clip':5.,'voice_weight':.1,
              'selection':'best mean dev loss; additional best CER diagnostic checkpoint, not quality acceptance'}
    if (args.output/'run.json').exists():
        run=json.loads((args.output/'run.json').read_text())
        if run['contract']!=contract:raise ValueError('Changed experiment contract; preserve output and start a new attempt')
        if run['status']=='complete':raise FileExistsError('Completed result immutable')
    else:
        args.output.mkdir(parents=True,exist_ok=False);source=args.output/'source';source.mkdir()
        for name in sources:shutil.copyfile(HERE/name,source/name)
        run={'schema':1,'status':'preparing','started_at':utc_now(),'contract':contract,'history':[],
             'train_examples':len(train),'validation_examples':len(valid),
             'train_songs':len({r['id'] for r in train}),'train_artists':len({corpus.songs[r['id']]['row']['artist_key'] for r in train}),
             'rejected_train':rejected_train,'rejected_validation':rejected_valid,
             'meaning':'duplicated real crop runtime only; no quality or initialization result' if args.mode=='runtime' else 'manual-section pretrained/scratch streaming encoder pilot; no exact-boundary or highlighting success claim'}
        atomic_json(args.output/'run.json',run)
    model=EmformerAcoustic(seed=args.seed,initialization=args.initialization).cuda()
    initialize_blank_prior(model,prior)
    optimizer=torch.optim.AdamW([{'params':model.encoder.parameters(),'lr':args.encoder_lr},
        {'params':list(model.ctc.parameters())+list(model.voice.parameters()),'lr':args.head_lr}],weight_decay=.01)
    rng=random.Random(args.seed);step=0;best=float('inf');elapsed=0.;latest=args.output/'latest.pt'
    best_cer=run.get('best_cer',float('inf'))
    if latest.exists():
        checkpoint=torch.load(latest,map_location='cpu',weights_only=False)
        if checkpoint['contract']!=contract:raise ValueError('Checkpoint contract changed')
        model.load_state_dict(checkpoint['model']);optimizer.load_state_dict(checkpoint['optimizer'])
        step,best,elapsed=checkpoint['step'],checkpoint['best'],checkpoint['elapsed']
        rng.setstate(checkpoint['rng']);torch.set_rng_state(checkpoint['torch_rng']);torch.cuda.set_rng_state(checkpoint['cuda_rng'])
        run['history']=[r for r in run['history'] if r['step']<=step]

    def loss(record):
        logits,activity,target,voice,known,_=forward_record(model,corpus,record,'cuda')
        with torch.backends.cudnn.flags(enabled=False):
            ctc=torch.nn.functional.ctc_loss(logits.log_softmax(-1).transpose(0,1),torch.from_numpy(target).cuda(),
                [logits.shape[1]],[len(target)],reduction='sum',zero_infinity=False)/max(1,len(target))
        if not len(target):ctc=ctc/logits.shape[1]
        mask=torch.from_numpy(known).cuda()
        activity_loss=torch.nn.functional.binary_cross_entropy_with_logits(activity[0,mask],torch.from_numpy(voice).cuda()[mask]) if known.any() else activity.sum()*0
        value=ctc+.1*activity_loss
        if not torch.isfinite(value):raise ValueError('Nonfinite supervision/loss; preserve failure')
        predicted=logits[0].argmax(-1).detach();tokens=[v for v in torch.unique_consecutive(predicted).cpu().tolist() if v]
        return value,{'ctc':float(ctc.detach()),'voice':float(activity_loss.detach()),'characters':len(target),
                      'character_errors':edit_distance(tokens,target.tolist()),'blank_fraction':float((predicted==0).float().mean())}

    def validate():
        model.eval();totals=[];metrics=[]
        with torch.inference_mode():
            for record in valid:
                value,details=loss(record);totals.append(float(value));metrics.append(details)
        model.train();text=[r for r in metrics if r['characters']];gaps=[r for r in metrics if not r['characters']]
        return {'loss':float(np.mean(totals)),'character_error_rate':sum(r['character_errors'] for r in metrics)/max(1,sum(r['characters'] for r in metrics)),
                'text_ctc':float(np.mean([r['ctc'] for r in text])) if text else None,
                'gap_ctc':float(np.mean([r['ctc'] for r in gaps])) if gaps else None,
                'blank_fraction':float(np.mean([r['blank_fraction'] for r in metrics])),
                'voice':float(np.mean([r['voice'] for r in metrics])),'text_examples':len(text),'gap_examples':len(gaps)}

    started=perf_counter();torch.cuda.reset_peak_memory_stats()
    def checkpoint(path):save_model(path,model,optimizer,step,best,rng,elapsed+perf_counter()-started,contract)
    if not latest.exists():
        scores=validate();best=scores['loss'];best_cer=scores['character_error_rate']
        run['history'].append({'step':0,'validation':scores,'elapsed_seconds':perf_counter()-started})
        checkpoint(args.output/'best.pt');checkpoint(args.output/'best-cer.pt');checkpoint(latest)
    run.update(status='running',pid=os.getpid(),parameters=sum(p.numel() for p in model.parameters()))
    atomic_json(args.output/'run.json',run);timings=[]
    while step<args.steps:
        reason='requested_stop' if (args.output/'stop-request.json').exists() else 'deadline' if time()>=args.deadline else 'time_limit' if elapsed+perf_counter()-started>=args.max_seconds else 'free_storage' if shutil.disk_usage(args.output).free<5*1024**3 else None
        if reason:run.update(status='checkpointed_budget_stop',stop_reason=reason);break
        model.train();optimizer.zero_grad(set_to_none=True)
        scale=min(1.,(step+1)/max(1,args.warmup))
        optimizer.param_groups[0]['lr']=args.encoder_lr*scale;optimizer.param_groups[1]['lr']=args.head_lr*scale
        begin=perf_counter()
        for _ in range(args.microbatch):
            value,details=loss(rng.choice(train));(value/args.microbatch).backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5)
        if not torch.isfinite(norm):raise ValueError('Nonfinite gradients')
        optimizer.step();torch.cuda.synchronize();timings.append(perf_counter()-begin);step+=1
        if step%args.eval_every==0 or step==args.steps:
            scores=validate();row={'step':step,'validation':scores,'elapsed_seconds':elapsed+perf_counter()-started,
                                  'optimizer_step_median_seconds':float(np.median(timings[-args.eval_every:])),
                                  'gradient_norm':float(norm),'learning_rate_scale':scale}
            run['history'].append(row)
            if scores['loss']<best:best=scores['loss'];checkpoint(args.output/'best.pt')
            if scores['character_error_rate']<best_cer:best_cer=scores['character_error_rate'];checkpoint(args.output/'best-cer.pt')
            checkpoint(latest);run['best_cer']=best_cer
            atomic_json(args.output/'run.json',run);print(json.dumps(row),flush=True)
    checkpoint(latest)
    run.update(status='complete' if step==args.steps else run['status'],finished_at=utc_now(),step=step,
               elapsed_seconds=elapsed+perf_counter()-started,peak_gpu_bytes=torch.cuda.max_memory_allocated(),
               best_cer=best_cer,best_sha256=sha256(args.output/'best.pt'),latest_sha256=sha256(latest))
    atomic_json(args.output/'run.json',run)
    print(json.dumps({key:run[key] for key in ('status','step','elapsed_seconds','peak_gpu_bytes','meaning')}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort',type=Path,default=HERE/'results/musdb-corpus-v1')
    parser.add_argument('--review',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--initialization',choices=['scratch','pretrained'],required=True)
    parser.add_argument('--mode',choices=['pilot','runtime'],default='pilot')
    parser.add_argument('--steps',type=int,default=2000);parser.add_argument('--eval-every',type=int,default=100)
    parser.add_argument('--microbatch',type=int,default=4);parser.add_argument('--max-seconds',type=int,default=3600)
    parser.add_argument('--encoder-lr',type=float,default=.00002);parser.add_argument('--head-lr',type=float,default=.001)
    parser.add_argument('--warmup',type=int,default=100);parser.add_argument('--validation-limit',type=int,default=160)
    parser.add_argument('--song-limit',type=int);parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--deadline',type=float,required=True);args=parser.parse_args()
    if min(args.steps,args.eval_every,args.microbatch,args.max_seconds,args.validation_limit)<1 or args.warmup<0 or not 0<args.encoder_lr<=.01 or not 0<args.head_lr<=.01 or time()>=args.deadline:
        parser.error('Invalid options or expired work period')
    with process_lock(ROOT/'experiments/streaming-alignment/results/gpu.lock'):fit(args)
