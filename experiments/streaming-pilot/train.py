"""One bounded/resumable model fit. Smoke results are weak-label diagnostics only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
from time import time, perf_counter
import numpy as np
import torch
from corpus import Corpus
from data import HERE, ROOT, atomic_json, sha256
from model import Acoustic, LABELS, STRIDE, RECEPTIVE
from recovery import process_lock, utc_now


def edit_distance(first, second):
    previous=list(range(len(second)+1))
    for index,a in enumerate(first,1):
        current=[index]
        for column,b in enumerate(second,1):
            current.append(min(current[-1]+1,previous[column]+1,previous[column-1]+(a!=b)))
        previous=current
    return previous[-1]


def save_model(path, model, optimizer, step, best, rng, elapsed, contract):
    temporary = path.with_suffix('.tmp')
    torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'step':step,'best':best,
                'rng':rng.getstate(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),
                'elapsed':elapsed,'contract':contract}, temporary)
    temporary.replace(path)


def fit(args):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.source=='community':
        from human_corpus import HumanCorpus
        if args.mode!='smoke' or args.initialization!='scratch' or args.review is None:
            raise ValueError('Three exposed community songs support a scratch engineering diagnostic only; not the main pilot')
        corpus=HumanCorpus(args.cohort,args.review)
    elif args.source=='musdb':
        from musdb_corpus import MusdbCorpus
        if args.architecture not in ('incremental','mel'):
            raise ValueError('Whole manual sections can exceed8seconds; use incremental, never split words by guessed times')
        corpus=MusdbCorpus(args.cohort,args.review,voice_proxy=not args.no_voice_proxy)
    else:
        corpus = Corpus(args.cohort, args.review)
    if args.mode == 'pilot' and args.review is None:
        raise ValueError('Pilot fit requires a resolved listening review; --mode smoke is explicitly weak/synthetic engineering only')
    subset = set(corpus.plan['scaling_subsets'][str(args.subset)]) if args.source=='muljam' else set(corpus.songs)
    train = [row for row in corpus.records['train'] if row['id'] in subset]
    if args.song_limit is not None:
        if args.source!='musdb' or args.mode=='smoke':raise ValueError('Song-limit scaling requires the manual-section pilot')
        ordered=sorted({r['id'] for r in train},key=lambda identity:hashlib.sha256(('musdb-scale-v1:'+corpus.songs[identity]['row']['title']).encode()).hexdigest())
        if not 1<=args.song_limit<=len(ordered):raise ValueError('Song limit outside available training pool')
        chosen=set(ordered[:args.song_limit]);train=[r for r in train if r['id'] in chosen]
    valid = corpus.records['valid']
    if args.mode == 'smoke':
        # Deterministic evenly spaced examples, including gap/voice masks. This
        # is an implementation diagnostic, not the requested data-scale result.
        train = [train[i] for i in np.linspace(0,len(train)-1,8,dtype=int)]
        valid = [valid[i] for i in np.linspace(0,len(valid)-1,8,dtype=int)]
    else:
        valid = [valid[i] for i in np.linspace(0,len(valid)-1,min(160,len(valid)),dtype=int)]
    payload = lambda rows: [{key:row[key] for key in ('id','line','left','right','targets','label_status')} for row in rows]
    names=['train.py','corpus.py','model.py','audit.py','data.py']
    if args.architecture in ('incremental','mel'):names+=['incremental_model.py']
    if args.architecture=='mel':names+=['mel_model.py']
    if args.source=='community': names+=['human_corpus.py','ultrastar.py']
    if args.source=='musdb':names+=['musdb_corpus.py','prepare_musdb.py','acquire_musdb.py']
    sources = {name:sha256(HERE/name) for name in names}
    selection=args.cohort/('selection.json' if args.source=='muljam' else 'manifest.json')
    contract = {'initialization':args.initialization,'mode':args.mode,'source':args.source,
                'architecture':args.architecture,'context_priming_seconds':args.prime_seconds,
                'subset':args.subset if args.source=='muljam' else None,'seed':args.seed,
                'selection_sha256':sha256(selection), 'sources':sources,
                'train_examples_sha256':hashlib.sha256(json.dumps(payload(train),sort_keys=True).encode()).hexdigest(),
                'valid_examples_sha256':hashlib.sha256(json.dumps(payload(valid),sort_keys=True).encode()).hexdigest(),
                'review_sha256':sha256(args.review) if args.review else None,
                'steps':args.steps,'microbatch':args.microbatch,'frontend_lr':.0002,'head_lr':.001,
                'voice_weight':.1,'labels':LABELS}
    if args.source=='musdb':contract['voice_supervision']='none except author no-singing sections' if args.no_voice_proxy else 'original studio vocal stem RMS proxy; never exact human boundaries or inference input'
    if args.song_limit is not None:contract['song_limit']=args.song_limit
    blank_prior=None
    if args.blank_initialization=='empirical':
        if args.architecture not in ('incremental','mel'):raise ValueError('Blank-prior experiment is scoped to incremental')
        frames=sum((r['right']-r['left']-RECEPTIVE)//STRIDE+1 for r in train)
        blank_prior=min(.98,max(.5,1-sum(len(r['targets']) for r in train)/frames))
        contract['blank_initialization']={'method':'training target density heuristic; CTC blank bias only','prior':blank_prior}
    if args.architecture in ('incremental','mel'):
        contract['initialization_scope']='all learned weights fresh' if args.initialization=='scratch' else 'cached speech CNN kernels only; normalization/GRU/heads fresh; no Transformer'
        if args.initialization=='pretrained':
            import torchaudio
            asset=ROOT/'experiments/lyrics-alignment/.models/torchhub/checkpoints'/Path(torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H._path).name
            contract['pretrained_asset_sha256']=sha256(asset)
    if (args.output/'run.json').exists():
        run = json.loads((args.output/'run.json').read_text())
        if run['contract'] != contract:
            raise ValueError('Changed source/data/options: preserve output and start a new attempt')
        if run['status'] == 'complete':
            raise FileExistsError('Completed result is immutable')
    else:
        args.output.mkdir(parents=True,exist_ok=False)
        source = args.output/'source'; source.mkdir()
        for name in sources:
            shutil.copyfile(HERE/name,source/name)
        run = {'schema':1,'status':'preparing','started_at':utc_now(),'contract':contract,'history':[],
               'train_examples':len(train),'validation_examples':len(valid),
               'train_artists':len({corpus.songs[row['id']]['row']['artist_key'] if args.source=='musdb' else row['id'] for row in train}),
               'meaning':('manual-section acoustic diagnostic; source train/development; no highlighting quality or scaling claim'
                          if args.source=='musdb' else 'community-chart scratch diagnostic; exposed regression train/development; no quality or scaling claim'
                          if args.source=='community' else 'weak-label engineering smoke; not a quality or scaling experiment')
                         if args.mode=='smoke' else 'author-transcribed section pilot; original-vocal energy proxy; no exact boundary references'
                         if args.source=='musdb' else 'review-sampled weak training pilot; most labels remain model-generated'}
        atomic_json(args.output/'run.json',run)
    if args.architecture in ('incremental','mel'):
        from incremental_model import IncrementalAcoustic,supervised_chunk
        if args.architecture=='mel':
            if args.initialization!='scratch':raise ValueError('Spectral candidate has no pretrained weight path')
            from mel_model import MelAcoustic
            model=MelAcoustic(args.seed).cuda()
        else:model=IncrementalAcoustic(args.seed,args.initialization).cuda()
        if blank_prior is not None:
            from incremental_model import initialize_blank_prior
            initialize_blank_prior(model,blank_prior)
    else:model = Acoustic(args.initialization,args.seed).cuda()
    front = list(model.features.parameters())
    heads = [p for name,p in model.named_parameters() if not name.startswith('features.')]
    optimizer = torch.optim.AdamW([{'params':front,'lr':.0002},{'params':heads,'lr':.001}],weight_decay=.01)
    ctc = torch.nn.CTCLoss(blank=0,reduction='sum',zero_infinity=False)
    rng = random.Random(args.seed)
    step, best, elapsed = 0,float('inf'),0.
    latest = args.output/'latest.pt'
    if latest.exists():
        state = torch.load(latest,map_location='cpu',weights_only=False)  # Own checkpoint only.
        if state['contract'] != contract:
            raise ValueError('Checkpoint contract differs')
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
        step,best,elapsed=state['step'],state['best'],state['elapsed']
        rng.setstate(state['rng']); torch.set_rng_state(state['torch_rng']); torch.cuda.set_rng_state(state['cuda_rng'])
        # A checkpoint is authoritative if run.json was interrupted just before
        # its atomic history update; never retain history beyond restored state.
        run['history']=[row for row in run['history'] if row['step']<=step]

    def loss(record):
        pcm,target,voice,known=corpus.example(record)
        samples=torch.from_numpy(pcm)[None].cuda()
        if args.architecture in ('incremental','mel'):
            start=max(0,record['left']-round(args.prime_seconds*16000))//STRIDE*STRIDE
            context=corpus.audio(record['id'])[start:record['left']]
            prefix=torch.from_numpy(context.copy())[None].cuda() if len(context) else None
            logits,activity=supervised_chunk(model,samples,prefix)
        else:logits,activity=model(samples)
        if logits.shape[1]!=len(voice):raise ValueError('Training and target frame grids differ')
        probabilities=logits.log_softmax(-1).transpose(0,1)
        with torch.backends.cudnn.flags(enabled=False):
            text_loss=ctc(probabilities,torch.from_numpy(target).cuda(),[logits.shape[1]],[len(target)])/max(1,len(target))
        # Gap-only CTC sums over frames; normalize so long gaps cannot dominate.
        if not len(target): text_loss=text_loss/logits.shape[1]
        mask=torch.from_numpy(known).cuda()
        activity_loss=torch.nn.functional.binary_cross_entropy_with_logits(activity[0,mask],torch.from_numpy(voice).cuda()[mask]) if known.any() else activity.sum()*0
        total=text_loss+.1*activity_loss
        if not torch.isfinite(total): raise ValueError('Nonfinite loss; do not hide invalid CTC supervision')
        decoded=logits[0].argmax(-1).detach()
        transcript=[value for value in torch.unique_consecutive(decoded).cpu().tolist() if value]
        return total,{'ctc':float(text_loss.detach()),'voice':float(activity_loss.detach()),
                      'blank_fraction':float((decoded==0).float().mean()),
                      'character_errors':edit_distance(transcript,target.tolist()),'characters':len(target)}

    def validate(records):
        model.eval(); totals=[];metrics=[]
        with torch.inference_mode():
            for record in records:
                value,details=loss(record); totals.append(float(value));metrics.append(details)
        model.train()
        characters=sum(row['characters'] for row in metrics)
        text=[m for m in metrics if m['characters']]
        gaps=[m for m in metrics if not m['characters']]
        return {'loss':float(np.mean(totals)),**{key:float(np.mean([m[key] for m in metrics])) for key in metrics[0]},
                'weak_character_error_rate':sum(row['character_errors'] for row in metrics)/max(1,characters),
                'text_examples':len(text),'gap_examples':len(gaps),
                'text_ctc':float(np.mean([m['ctc'] for m in text])) if text else None,
                'gap_ctc':float(np.mean([m['ctc'] for m in gaps])) if gaps else None}

    started=perf_counter(); torch.cuda.reset_peak_memory_stats()
    if not latest.exists():
        scores=validate(valid);best=scores['loss']
        run['history'].append({'step':0,'validation':scores,'training_diagnostic':validate(train) if args.mode=='smoke' else None,'elapsed_seconds':0})
        save_model(args.output/'best.pt',model,optimizer,0,best,rng,0,contract)
        save_model(latest,model,optimizer,0,best,rng,0,contract)
    run.update(status='running',pid=os.getpid(),parameters=sum(p.numel() for p in model.parameters()))
    atomic_json(args.output/'run.json',run)
    while step < args.steps:
        if (args.output/'stop-request.json').is_file():
            run['status']='checkpointed_requested_stop'
            run['stop_request_sha256']=sha256(args.output/'stop-request.json');break
        if time()>=args.deadline or elapsed+perf_counter()-started>=args.max_seconds or shutil.disk_usage(args.output).free<5*1024**3:
            run['status']='checkpointed_budget_stop'; break
        model.train();optimizer.zero_grad(set_to_none=True);training=[]
        for _ in range(args.microbatch):
            value,details=loss(rng.choice(train));(value/args.microbatch).backward();training.append(details)
        norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5))
        if not np.isfinite(norm): raise ValueError('Nonfinite gradients')
        optimizer.step();step+=1
        if step%args.eval_every==0 or step==args.steps:
            scores=validate(valid);seconds=elapsed+perf_counter()-started
            row={'step':step,'validation':scores,'training':{key:float(np.mean([m[key] for m in training])) for key in training[0]},
                 'training_diagnostic':validate(train) if args.mode=='smoke' else None,'elapsed_seconds':seconds}
            run['history'].append(row)
            if scores['loss']<best:
                best=scores['loss'];save_model(args.output/'best.pt',model,optimizer,step,best,rng,seconds,contract)
            save_model(latest,model,optimizer,step,best,rng,seconds,contract)
            atomic_json(args.output/'run.json',run);print(json.dumps(row),flush=True)
    seconds=elapsed+perf_counter()-started
    save_model(latest,model,optimizer,step,best,rng,seconds,contract)
    run.update(status='complete' if step==args.steps else run['status'],finished_at=utc_now(),step=step,
               elapsed_seconds=seconds,peak_gpu_bytes=torch.cuda.max_memory_allocated(),
               best_sha256=sha256(args.output/'best.pt'),latest_sha256=sha256(latest))
    atomic_json(args.output/'run.json',run)
    print(json.dumps({key:run[key] for key in ('status','step','elapsed_seconds','peak_gpu_bytes','meaning')}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cohort',type=Path,default=HERE/'results/pilot-v1')
    p.add_argument('--source',choices=['muljam','community','musdb'],default='muljam')
    p.add_argument('--architecture',choices=['windowed','incremental','mel'],default='windowed')
    p.add_argument('--prime-seconds',type=float)
    p.add_argument('--review',type=Path)
    p.add_argument('--no-voice-proxy',action='store_true',help='MUSDB ablation: remove original-vocal energy positives')
    p.add_argument('--song-limit',type=int,help='MUSDB pilot: deterministic nested training-song subset')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mode',choices=['smoke','pilot'],default='smoke')
    p.add_argument('--initialization',choices=['scratch','pretrained'],required=True)
    p.add_argument('--blank-initialization',choices=['legacy','empirical'],default='legacy')
    p.add_argument('--subset',type=int,choices=[50,200],default=50)
    p.add_argument('--steps',type=int,default=300)
    p.add_argument('--microbatch',type=int,default=4)
    p.add_argument('--eval-every',type=int,default=50)
    p.add_argument('--max-seconds',type=int,default=1800)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--deadline',type=float,required=True)
    args=p.parse_args()
    if args.prime_seconds is None:args.prime_seconds=0. if args.architecture=='windowed' else 8.
    if not 0<=args.prime_seconds<=8 or (args.architecture=='windowed' and args.prime_seconds!=0):
        raise ValueError('Incremental requires0–8s causal priming; windowed priming must be0')
    if args.steps<1 or args.microbatch<1 or args.eval_every<1 or time()>=args.deadline:
        raise ValueError('Invalid options or expired work period')
    with process_lock(ROOT/'experiments/streaming-alignment/results/gpu.lock'):
        fit(args)
