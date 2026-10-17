"""Paired studio-accompaniment curriculum against the frozen LR continuation.

Preserve parent outputs. Carry optimizer moments/RNG, identical data/CTC/priming;
change training audio only versus continue_mel.py's declared LR intervention.
Start from the SAME7180 parent, rows and RNG. Source is kept separate because
that control trainer is currently active and must remain exactly resumable.
This is scratch lineage; no pretrained/teacher labels or data-scaling claim.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
from time import time,perf_counter
import numpy as np
import torch
from data import HERE,ROOT,atomic_json,sha256
from incremental_model import supervised_chunk
from mel_model import MelAcoustic
from model import STRIDE
from musdb_corpus import MusdbCorpus
from curriculum_audio import StudioAudio,background_gain
from continue_mel import rates,prepare_parent
from recovery import process_lock,utc_now
from train import edit_distance,save_model


def fit(args):
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    args.output.mkdir(parents=True,exist_ok=True)
    parent,parent_hash=prepare_parent(args.parent,args.output)
    old=parent['contract'];corpus=MusdbCorpus(args.cohort,args.review)
    if old['microbatch']!=4:raise ValueError('Paired input experiment requires the same four-example accumulation')
    studio=StudioAudio(corpus)
    train=corpus.records['train'];valid=corpus.records['valid']
    valid=[valid[i] for i in np.linspace(0,len(valid)-1,min(160,len(valid)),dtype=int)]
    def row_hash(rows):
        payload=[{key:r[key] for key in ('id','line','left','right','targets','label_status')} for r in rows]
        return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    if (sha256(args.cohort/'manifest.json')!=old['selection_sha256'] or sha256(args.review)!=old['review_sha256']
            or row_hash(train)!=old['train_examples_sha256'] or row_hash(valid)!=old['valid_examples_sha256']):
        raise ValueError('Parent data/review/selection differs')
    sources={name:sha256(HERE/name) for name in ('train_mel_curriculum.py','continue_mel.py','curriculum_audio.py','train.py','model.py','mel_model.py','incremental_model.py','musdb_corpus.py','data.py')}
    contract={**old,'sources':sources,'parent_checkpoint_sha256':parent_hash,'parent_source':str(args.parent.resolve()),'parent_step':parent['step'],
              'initialization_scope':'continued own scratch-lineage model/AdamW/RNG; no pretrained speech weights or features',
              'parent_elapsed_seconds':parent['elapsed'],'blank_bias_reset':False,
              'input_policy':'training-only original-vocal/mixture interpolation; identical gain over target and causal prefix; real mixtures for every validation/inference',
              'curriculum_ramp_updates':args.ramp_updates,'microbatch_starting_background_gains':[0.,.25,.5,1.],
              'paired_control':'continue_mel.py from same7180parent, examples/RNG/loss/optimizer/LRs; input interpolation is the only training intervention versus that control',
              'steps':args.steps,'frontend_lr':args.frontend_lr,'head_lr':args.head_lr,
              'learning_rate_schedule':'cosine from declared rates to0.1timesrates across continuation updates',
              'optimizer_policy':'carry parent AdamW moments and RNG; replace learning rates only'}
    if (args.output/'run.json').exists():
        run=json.loads((args.output/'run.json').read_text())
        if run['contract']!=contract:raise ValueError('Changed continuation contract')
        if run['status']=='complete':raise FileExistsError('Completed continuation immutable')
    else:
        source=args.output/'source';source.mkdir()
        for name in sources:shutil.copyfile(HERE/name,source/name)
        run={'schema':1,'status':'preparing','contract':contract,'history':[], 'started_at':utc_now(),
             'meaning':'paired scratch training-input curriculum from same parent as LR control; not scaling or first-listen success'}
        atomic_json(args.output/'run.json',run)
    latest=args.output/'latest.pt';state=torch.load(latest,map_location='cpu',weights_only=False) if latest.exists() else parent
    if latest.exists() and state['contract']!=contract:raise ValueError('Resume checkpoint differs')
    model=MelAcoustic().cuda();model.load_state_dict(state['model'])
    front=list(model.features.parameters());heads=[p for name,p in model.named_parameters() if not name.startswith('features.')]
    optimizer=torch.optim.AdamW([{'params':front},{'params':heads}],weight_decay=.01)
    optimizer.load_state_dict(state['optimizer']);rng=random.Random();rng.setstate(state['rng'])
    torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state(state['cuda_rng'])
    step=state['step'] if latest.exists() else 0;elapsed=state['elapsed'] if latest.exists() else 0.;best=state['best'] if latest.exists() else float('inf')
    run['history']=[r for r in run['history'] if r['step']<=step]
    del parent,state
    def loss(record,gain=1.):
        pcm,target,voice,known=corpus.example(record)
        start=max(0,record['left']-round(old['context_priming_seconds']*16000))//STRIDE*STRIDE
        prefix=corpus.audio(record['id'])[start:record['left']]
        if gain!=1:
            augmented=studio.interval(record['id'],start,record['right'],gain)
            prefix=augmented[:record['left']-start];pcm=augmented[record['left']-start:]
        context=torch.from_numpy(prefix.copy())[None].cuda() if len(prefix) else None
        logits,activity=supervised_chunk(model,torch.from_numpy(pcm)[None].cuda(),context)
        if logits.shape[1]!=len(voice):raise ValueError('Changed target frame grid')
        with torch.backends.cudnn.flags(enabled=False):
            ctc=torch.nn.functional.ctc_loss(logits.log_softmax(-1).transpose(0,1),torch.from_numpy(target).cuda(),
                [logits.shape[1]],[len(target)],reduction='sum',zero_infinity=False)/max(1,len(target))
        if not len(target):ctc=ctc/logits.shape[1]
        mask=torch.from_numpy(known).cuda()
        activity_loss=torch.nn.functional.binary_cross_entropy_with_logits(activity[0,mask],torch.from_numpy(voice).cuda()[mask]) if known.any() else activity.sum()*0
        value=ctc+.1*activity_loss
        if not torch.isfinite(value):raise ValueError('Nonfinite loss')
        decoded=logits[0].argmax(-1).detach();tokens=[v for v in torch.unique_consecutive(decoded).cpu().tolist() if v]
        return value,{'characters':len(target),'errors':edit_distance(tokens,target.tolist()),'ctc':float(ctc.detach()),
                      'voice':float(activity_loss.detach()),'blank_fraction':float((decoded==0).float().mean())}
    def validate():
        model.eval();values=[];details=[]
        with torch.inference_mode():
            for row in valid:
                value,detail=loss(row);values.append(float(value));details.append(detail)
        text=[r for r in details if r['characters']];gaps=[r for r in details if not r['characters']]
        return {'loss':float(np.mean(values)),'character_error_rate':sum(r['errors'] for r in details)/max(1,sum(r['characters'] for r in details)),
                'text_ctc':float(np.mean([r['ctc'] for r in text])),'gap_ctc':float(np.mean([r['ctc'] for r in gaps])),
                'voice':float(np.mean([r['voice'] for r in details])),'blank_fraction':float(np.mean([r['blank_fraction'] for r in details]))}
    started=perf_counter();torch.cuda.reset_peak_memory_stats()
    def save(path):save_model(path,model,optimizer,step,best,rng,elapsed+perf_counter()-started,contract)
    if not latest.exists():
        scores=validate();best=scores['loss'];run['history'].append({'step':0,'validation':scores,'elapsed_seconds':perf_counter()-started})
        save(args.output/'best.pt');save(latest)
    run.update(status='running',pid=os.getpid());atomic_json(args.output/'run.json',run)
    while step<args.steps:
        reason='request' if (args.output/'stop-request.json').exists() else 'deadline' if time()>=args.deadline else 'time' if elapsed+perf_counter()-started>=args.max_seconds else 'storage' if shutil.disk_usage(args.output).free<5*1024**3 else None
        if reason:run.update(status='checkpointed_budget_stop',stop_reason=reason);break
        model.train();optimizer.zero_grad(set_to_none=True)
        for group,rate in zip(optimizer.param_groups,rates(step,args.steps,args.frontend_lr,args.head_lr)):group['lr']=rate
        for microbatch_index in range(old['microbatch']):
            value,_=loss(rng.choice(train),background_gain(step,microbatch_index,args.ramp_updates));(value/old['microbatch']).backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5)
        if not torch.isfinite(norm):raise ValueError('Nonfinite gradients')
        optimizer.step();step+=1
        if step%args.eval_every==0 or step==args.steps:
            scores=validate();run['history'].append({'step':step,'lineage_updates':contract['parent_step']+step,
                'validation':scores,'elapsed_seconds':elapsed+perf_counter()-started,'learning_rates':[g['lr'] for g in optimizer.param_groups],
                'background_gains':[background_gain(step-1,i,args.ramp_updates) for i in range(old['microbatch'])]})
            if scores['loss']<best:best=scores['loss'];save(args.output/'best.pt')
            save(latest);atomic_json(args.output/'run.json',run);print(json.dumps(run['history'][-1]),flush=True)
    save(latest);run.update(status='complete' if step==args.steps else run['status'],step=step,finished_at=utc_now(),
        elapsed_seconds=elapsed+perf_counter()-started,peak_gpu_bytes=torch.cuda.max_memory_allocated(),latest_sha256=sha256(latest))
    atomic_json(args.output/'run.json',run);print(json.dumps({k:run[k] for k in ('status','step','elapsed_seconds','peak_gpu_bytes')}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--cohort',type=Path,default=HERE/'results/musdb-corpus-v1');parser.add_argument('--review',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=3000);parser.add_argument('--eval-every',type=int,default=250)
    parser.add_argument('--frontend-lr',type=float,default=.0001);parser.add_argument('--head-lr',type=float,default=.0002)
    parser.add_argument('--ramp-updates',type=int,default=1500)
    parser.add_argument('--max-seconds',type=int,default=2400);parser.add_argument('--deadline',type=float,required=True)
    args=parser.parse_args()
    if min(args.steps,args.eval_every,args.max_seconds,args.ramp_updates)<1 or args.steps<args.ramp_updates or time()>=args.deadline:parser.error('Invalid options/deadline; finish with full-mixture training')
    rates(0,args.steps,args.frontend_lr,args.head_lr)
    with process_lock(ROOT/'experiments/streaming-alignment/results/gpu.lock'):fit(args)
