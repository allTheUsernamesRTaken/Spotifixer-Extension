"""Bounded domain/context adaptation from independent MODEL phone labels only."""
import argparse
from datetime import datetime,timezone
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter,time
import numpy as np
import torch
from torch.nn import functional as F
from prepare_muljam import HERE,atomic_json,sha256
from sofa_heads import SofaHeads,CLASSES
from sofa_data import Corpus,received_window,verify_targets,SELECTION,TEACHER
sys.path.insert(0,str(HERE.parent/'streaming-alignment'))
from recovery import append_event,process_lock


def host_memory():
    try:
        import psutil
        memory=psutil.Process().memory_info()
        return {'working_set_bytes':memory.rss,'peak_working_set_bytes':getattr(memory,'peak_wset',None)}
    except ImportError:
        return {'measurement':'psutil unavailable; no dependency installed for metrics'}


def features(worker,native):
    with torch.no_grad():
        mel=worker.extractor(torch.from_numpy(native).cuda()[None]); std=mel.std()
        if not torch.isfinite(std): raise ValueError('Nonfinite training mel')
        if std<=1e-8: return None
        return ((mel-mel.mean())/std).repeat_interleave(4,dim=-1).transpose(1,2)


def losses(raw,target):
    positions=torch.as_tensor(target['positions'],device='cuda')
    phones=torch.as_tensor(target['phones'],device='cuda')
    edge_known=torch.as_tensor(target['edge_known'],device='cuda')
    edges=torch.as_tensor(target['edges'],device='cuda')
    if len(positions) and int(positions.max())>=len(raw): raise ValueError('Target outside actual model grid')
    selected=raw[positions]; known=phones>=0
    count=int(known.sum()); edge_count=int(edge_known.sum())
    ce=F.cross_entropy(selected[known,2:],phones[known],reduction='sum') if count else raw.sum()*0
    bce=F.binary_cross_entropy_with_logits(selected[edge_known,0],edges[edge_known],reduction='sum') if edge_count else raw.sum()*0
    return ce,bce,count,edge_count


def forward(worker,mel,target):
    if mel is None:
        # Same finite silence/background fallback as deployed research worker.
        rows=int(target['positions'].max())+1 if len(target['positions']) else 1
        raw=torch.full((rows,42),-40.,device='cuda'); raw[:,2]=0.; raw[:,0]=float(np.log(.1/.9))
    else: raw=worker.model.head(worker.model.backbone(mel))[0]
    return losses(raw,target)


@torch.inference_mode()
def validation(worker,cache):
    worker.model.eval(); songs=[]; started=perf_counter()
    for identity,examples in cache.items():
        ce=bce=0.; count=edge_count=0
        for mel,target in examples:
            result=forward(worker,mel.cuda() if mel is not None else None,target)
            a,b,n,m=result; ce+=float(a); bce+=float(b); count+=n; edge_count+=m
        if not count or not edge_count: raise ValueError('Validation artist has no known labels')
        songs.append({'id':identity,'known_phone_frames':count,'known_edge_frames':edge_count,
            'frame_ce':ce/count,'boundary_bce':bce/edge_count,'combined_loss':ce/count+.1*bce/edge_count,
            'windows':len(examples)})
    if len(songs)!=10: raise ValueError('All ten validation artists required')
    return {'loss':float(np.mean([s['combined_loss'] for s in songs])),'songs':songs,'seconds':perf_counter()-started}


def contract(worker,corpus):
    import soundfile as sf
    fixture=HERE.parents[1]/'local_sync/.state/qa-1792124703184/jobs/645a5ebc4ba3c76e89c2290f/audio.wav'
    pcm,rate=sf.read(fixture,frames=12*16000,dtype='float32')
    if rate!=16000: raise ValueError('Actual capture fixture required')
    maximum=0.; checks=[]
    for first in range(0,len(pcm),3840):
        _,header=worker.push(pcm[first:first+3840])
        count=min(first+3840,len(pcm)); native,origin=received_window(pcm,count)
        expected=worker.last_window
        error=float(np.abs(native-expected['native_pcm']).max()); maximum=max(maximum,error)
        if error!=0 or origin!=expected['origin_frame']: raise ValueError('Training window differs from actual received stream')
        changed=pcm.copy(); changed[count:]=0
        other,other_origin=received_window(changed,count)
        if not np.array_equal(native,other) or other_origin!=origin: raise ValueError('Training window reads future PCM')
        if count in (3840,96000,115200,192000): checks.append({'samples':count,'max_pcm_error':error})
    prepared=features(worker,native)
    if prepared is None: raise ValueError('Nonconstant actual capture parity fixture required')
    with torch.inference_mode():
        direct=worker.model.head(worker.model.backbone(prepared))[0][:,2:].log_softmax(-1).cpu().numpy()
    mel_head_error=float(np.abs(direct-worker.frame_cache).max())
    if mel_head_error!=0: raise ValueError('Training preprocessing differs from inference heads')
    if corpus.classes!=CLASSES: raise ValueError('Training/inference phone vocabulary differs')
    identity=corpus.ids['train'][0]; native,target=corpus.example(identity,6*16000)
    mel=features(worker,native)
    worker.model.train(); worker.model.zero_grad(set_to_none=True)
    a,b,n,m=forward(worker,mel,target); loss=a/n+.1*b/m; loss.backward()
    if not all(p.grad is None or torch.isfinite(p.grad).all() for p in worker.model.parameters()): raise ValueError('Nonfinite gradient smoke')
    gradient_parameters=sum(p.numel() for p in worker.model.parameters() if p.grad is not None)
    worker.model.zero_grad(set_to_none=True)
    return {'passed':True,'label_contract':verify_targets(),'window_checks':checks,'maximum_received_pcm_error':maximum,
        'actual_fixture_sha256':sha256(fixture),'gradient_smoke_loss':float(loss.detach()),'gradient_parameters':gradient_parameters,
        'training_preprocessing_head_max_error':mel_head_error,'base_model_sha256':worker.model_sha256,'code_revision':worker.code_revision,
        'limits':'MODEL labels only; gradients and protocol checks are not alignment quality'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'results/sofa-adaptation-v1')
    parser.add_argument('--deadline',type=float,required=True)
    parser.add_argument('--contract-only',action='store_true')
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=False)
    if shutil.disk_usage(args.output).free<3*1024**3 or time()>=args.deadline: raise TimeoutError('Adaptation deadline/disk')
    condition_sha=None
    if not args.contract_only:
        condition=HERE.parents[1]/'docs/evidence/2026-10-16/sofa-head-causal-v1.json'
        prerequisite=json.loads(condition.read_text()); condition_sha=sha256(condition)
        if (len(prerequisite['songs'])!=5 or {s['id'] for s in prerequisite['songs']}!={'jam01','jam02','fresh03','fresh08','new01'}
                or prerequisite['plan_sha256']!=sha256(HERE/'sofa-frame-plan-v1.json')
                or prerequisite['frozen_predictions_sha256']!=sha256(HERE/'results/sofa-head-causal-v1/frozen.json')):
            raise ValueError('Exact frozen head-trial regression receipt required')
        if all(song['passes_gate'] for song in prerequisite['songs']): raise ValueError('Adaptation condition not met; evaluate working candidate first')
    sources=('train_sofa_frame.py','sofa_data.py','sofa_heads.py','sofa_stream.py','sofa-adaptation-plan-v1.json',
        'sofa-edge-label-amendment-v1.json','display-precision-amendment-v1.json','display-precision-union-amendment-v1.json')
    source=args.output/'source'; source.mkdir()
    for name in sources: shutil.copyfile(HERE/name,source/name)
    atomic_json(args.output/'experiment.json',{'plan_commit':'a24451b','plan_sha256':sha256(HERE/'sofa-adaptation-plan-v1.json'),
        'source_sha256':{name:sha256(source/name) for name in sources},'selection_sha256':SELECTION,
        'teacher_manifest_sha256':TEACHER,'deadline_epoch':args.deadline,'human_annotations_read':False,
        'prior_evaluation_receipt_sha256':condition_sha,'prior_evaluation_role':'Failure gate only, never fitting or parameter selection',
        'torch_version':torch.__version__,'cuda_version':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),
        'library_versions':{name:version(name) for name in ('numpy','scipy','soundfile','librosa','einops')},
        'precision':'float32, no AMP/TF32','microbatching':'four independently preprocessed windows, gradient accumulation; no cross-example padding'})
    torch.set_num_threads(4); torch.manual_seed(0)
    corpus=Corpus(); worker=SofaHeads(args.deadline)
    checked=contract(worker,corpus); atomic_json(args.output/'contract.json',checked)
    print(json.dumps({'contract_passed':True,'corpus_pcm_ram_bytes':corpus.input_bytes,'contract':checked}),flush=True)
    if args.contract_only: return
    cache={}; tick=perf_counter()
    with torch.inference_mode():
        for identity in corpus.ids['valid']:
            cache[identity]=[]
            for endpoint in corpus.validation_endpoints(identity):
                if time()>=args.deadline: raise TimeoutError('Validation preparation deadline')
                native,target=corpus.example(identity,endpoint); mel=features(worker,native)
                cache[identity].append((mel.cpu() if mel is not None else None,target))
    cache_seconds=perf_counter()-tick
    del worker; torch.cuda.empty_cache(); candidates=[]
    for kind in ('head','full'):
        if time()>=args.deadline: raise TimeoutError('Candidate deadline')
        worker=SofaHeads(args.deadline); torch.manual_seed(0); rng=np.random.default_rng(0)
        for p in worker.model.backbone.parameters(): p.requires_grad_(kind=='full')
        parameters=[{'params':worker.model.head.parameters(),'lr':1e-4}]
        if kind=='full': parameters.append({'params':worker.model.backbone.parameters(),'lr':1e-5})
        optimizer=torch.optim.AdamW(parameters,weight_decay=.01)
        directory=args.output/kind; directory.mkdir(); started=perf_counter(); started_epoch=time()
        evaluated=validation(worker,cache); best_loss=evaluated['loss']; best_step=0
        module=worker.model.head if kind=='head' else worker.model
        best={k:v.detach().cpu().clone() for k,v in module.state_dict().items()}
        append_event(directory/'curves.jsonl',{'step':0,'validation':evaluated})
        torch.cuda.reset_peak_memory_stats(); skipped=0; drawn=0; last_step=0; stop='step_cap'
        for step in range(1,2001):
            if time()>=args.deadline or time()-started_epoch>=45*60:
                stop='work_deadline' if time()>=args.deadline else 'candidate45minute_cap'; break
            worker.model.train(); optimizer.zero_grad(set_to_none=True); loss_sum=0.
            for microbatch in range(4):
                _,native,target=corpus.sample(rng); drawn+=1
                if not len(target['positions']): skipped+=1; continue
                mel=features(worker,native)
                a,b,n,m=forward(worker,mel,target)
                loss=(a/max(n,1)+.1*b/max(m,1))/4
                if not torch.isfinite(loss): raise ValueError('Nonfinite weak training loss')
                loss_sum+=float(loss.detach())
                if loss.requires_grad: loss.backward()
                else: skipped+=1
            torch.nn.utils.clip_grad_norm_(module.parameters(),5.,error_if_nonfinite=True)
            optimizer.step(); last_step=step
            if step%100==0:
                evaluated=validation(worker,cache)
                if evaluated['loss']<best_loss:
                    best_loss=evaluated['loss']; best_step=step
                    best={k:v.detach().cpu().clone() for k,v in module.state_dict().items()}
                append_event(directory/'curves.jsonl',{'step':step,'training_loss':loss_sum,'validation':evaluated,
                    'elapsed_seconds':perf_counter()-started,'best_step':best_step})
                print(json.dumps({'kind':kind,'step':step,'validation_loss':evaluated['loss'],'best_step':best_step,
                    'elapsed_seconds':perf_counter()-started}),flush=True)
        state=directory/'selected.pt'; torch.save(best,state)
        result={'kind':kind,'steps':last_step,'selected_step':best_step,'selected_weak_loss':best_loss,
            'selected_state_sha256':sha256(state),'state_bytes':state.stat().st_size,'stop_reason':stop,
            'wall_seconds':perf_counter()-started,'drawn_training_windows':drawn,'no_gradient_windows':skipped,
            'trainable_parameters':sum(p.numel() for p in worker.model.parameters() if p.requires_grad),
            'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated(),'experiment_sha256':sha256(args.output/'experiment.json'),
            'host_process_memory':host_memory(),
            'curves_sha256':sha256(directory/'curves.jsonl'),'reference_role':'MODEL labels only; no human fitting/selection'}
        atomic_json(directory/'receipt.json',result); candidates.append(result)
        del optimizer,worker,module,best; torch.cuda.empty_cache()
        if sum(p.stat().st_size for p in args.output.rglob('*') if p.is_file())>512*1024**2: raise ValueError('Adaptation output cap')
    result={'created_utc':datetime.now(timezone.utc).isoformat(),'plan_commit':'a24451b','candidates':candidates,
        'contract_sha256':sha256(args.output/'contract.json'),'experiment_sha256':sha256(args.output/'experiment.json'),
        'validation_cache_preparation_seconds':cache_seconds,'pcm_ram_bytes':corpus.input_bytes,
        'validation_cache_bytes':sum(m.numel()*m.element_size() for examples in cache.values() for m,_ in examples if m is not None),
        'mode':'Offline training using MODEL labels, received-window inputs; no streaming accuracy claim'}
    atomic_json(args.output/'receipt.json',result); print(json.dumps(result),flush=True)


if __name__=='__main__':
    with process_lock(HERE.parent/'streaming-alignment/results/gpu.lock'): main()
