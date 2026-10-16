"""Fixed dense phoneme distillation from independent offline teacher labels."""
import argparse
import json
from pathlib import Path
import random
import shutil
import sys
from time import perf_counter,time
import numpy as np
import torch
from prepare_muljam import HERE,atomic_json,sha256
from train_phone_head import read_matrices
from muljam_head import Head,verify_contract
from audit_muljam import audit
sys.path.insert(0,str(HERE.parent/'streaming-alignment'))
from recovery import process_lock


def load_data(args):
    features=args.cohort/'features'
    manifest=json.loads((features/'manifest.json').read_text())
    teacher=json.loads((args.teacher/'manifest.json').read_text())
    if manifest['status']!='complete' or teacher['status']!='complete' or teacher['features_manifest_sha256']!=sha256(features/'manifest.json'):
        raise ValueError('Complete fixed teacher/features required')
    with np.load(features/'standardization.npz') as stats:
        mean,scale=stats['mean'].astype(np.float32),stats['scale'].astype(np.float32)
    records={'train':[],'valid':[]}
    classes=None
    for key,batch in sorted(teacher['batches'].items()):
        path=args.teacher/batch['labels_file']
        if sha256(path)!=batch['labels_sha256']: raise ValueError('Teacher labels changed')
        labels=json.loads(path.read_text())
        if classes is None: classes=labels['classes']
        if labels['classes']!=classes: raise ValueError('Teacher class order changed')
        feature_path=features/manifest['batches'][key]['directory']/'bottleneck.ark'
        if sha256(feature_path)!=manifest['batches'][key]['feature_ark_sha256']: raise ValueError('Fullprecision feature ark changed')
        matrices=read_matrices(feature_path)
        if set(matrices)!=set(labels['labels']): raise ValueError('Teacher/feature identities differ')
        for identity,matrix in matrices.items():
            target=np.asarray(labels['labels'][identity],dtype=np.int64)
            if len(target)!=len(matrix) or target.min() < -1 or target.max()>=40 or len(matrix)<128:
                raise ValueError('Dense teacher grid/class bound failed')
            row=manifest['songs'][identity]
            records[row['split']].append({'id':identity,'artist_id':row['artist_id'],
                'x':torch.from_numpy((matrix-mean)/scale),'y':torch.from_numpy(target)})
    if len(records['train'])!=64 or len(records['valid'])!=10 or {r['artist_id'] for r in records['train']}&{r['artist_id'] for r in records['valid']}:
        raise ValueError('Fixed dense artist split differs')
    return records,mean,scale,classes


def fit(kind,args,data,mean,scale,classes):
    output=args.output/kind; output.mkdir(parents=True,exist_ok=True)
    source_hash=sha256(__file__)
    if (output/'result.json').exists():
        result=json.loads((output/'result.json').read_text())
        if result['status'] in ('complete','time_cap_complete'):
            if result['selected_sha256']!=sha256(output/'best.pt') or result['trainer_source_sha256']!=source_hash: raise ValueError('Completed dense experiment changed')
            return
    torch.manual_seed(0); np.random.seed(0); rng=random.Random(0)
    model=Head(kind).cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    history=[]; completed=0; elapsed=0.; best=float('inf')
    manifest_hash=sha256(args.cohort/'features/manifest.json')
    teacher_hash=sha256(args.teacher/'manifest.json')
    def validation():
        model.eval()
        sums={'ce':0.,'frames':0,'correct':0,'background_frames':0,'background_correct':0,
              'speech_frames':0,'speech_correct':0,'ignored':0,'false_voice':0,'missed_voice':0}
        with torch.inference_mode():
            for row in data['valid']:
                for start in range(0,len(row['x']),512):
                    end=min(len(row['x']),start+512); left=max(0,start-28)
                    logits=model(row['x'][left:end][None].cuda())[0,start-left:]
                    target=row['y'][start:end].cuda(); valid=target>=0
                    loss=torch.nn.functional.cross_entropy(logits,target,ignore_index=-1,reduction='sum')
                    if not torch.isfinite(loss): raise ValueError('Nonfinite dense validation CE')
                    pred=logits.argmax(-1); background=target==0; speech=target>0
                    sums['ce']+=float(loss); sums['frames']+=int(valid.sum()); sums['correct']+=int(((pred==target)&valid).sum())
                    sums['ignored']+=int((~valid).sum()); sums['background_frames']+=int(background.sum()); sums['speech_frames']+=int(speech.sum())
                    sums['background_correct']+=int(((pred==0)&background).sum()); sums['speech_correct']+=int(((pred==target)&speech).sum())
                    sums['false_voice']+=int(((pred!=0)&background).sum()); sums['missed_voice']+=int(((pred==0)&speech).sum())
        model.train()
        return {'ce':sums['ce']/sums['frames'],'teacher_agreement':sums['correct']/sums['frames'],
                'speech_teacher_agreement':sums['speech_correct']/sums['speech_frames'],
                'background_teacher_agreement':sums['background_correct']/sums['background_frames'],
                'false_voice_rate':sums['false_voice']/sums['background_frames'],'missed_voice_rate':sums['missed_voice']/sums['speech_frames'],
                'supervised_frames':sums['frames'],'ignored_spn_frames':sums['ignored']}
    def save(path,seconds):
        temporary=path.with_suffix('.tmp')
        torch.save({'kind':kind,'objective':'dense_phone_ce','model':model.state_dict(),'optimizer':optimizer.state_dict(),
            'step':completed,'elapsed_training_seconds':seconds,'best_loss':best,'history':history,'random_state':rng.getstate(),
            'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),'mean':mean,'scale':scale,'classes':classes,
            'features_manifest_sha256':manifest_hash,'teacher_manifest_sha256':teacher_hash,'trainer_source_sha256':source_hash,
            'head_source_sha256':sha256(HERE/'muljam_head.py')},temporary)
        temporary.replace(path)
    latest=output/'latest.pt'
    if latest.exists():
        previous=torch.load(latest,map_location='cpu',weights_only=False)  # Own local checkpoint only.
        if (previous['features_manifest_sha256']!=manifest_hash or previous['teacher_manifest_sha256']!=teacher_hash
                or previous['trainer_source_sha256']!=source_hash or previous['head_source_sha256']!=sha256(HERE/'muljam_head.py')):
            raise ValueError('Cannot resume with changed frozen dense inputs/source')
        model.load_state_dict(previous['model']); optimizer.load_state_dict(previous['optimizer'])
        completed=previous['step']; elapsed=previous['elapsed_training_seconds']; best=previous['best_loss']; history=previous['history']
        rng.setstate(previous['random_state']); torch.set_rng_state(previous['torch_rng']); torch.cuda.set_rng_state(previous['cuda_rng'])
    else:
        scores=validation(); best=scores['ce']; history.append({'step':0,'validation':scores})
        save(output/'best.pt',0.); save(latest,0.)
        print(json.dumps({'kind':kind,'step':0,'validation':scores}),flush=True)
    torch.cuda.reset_peak_memory_stats(); started=perf_counter(); status='complete'
    for step in range(completed+1,3001):
        if time()>=args.deadline or elapsed+perf_counter()-started>=1800:
            status='deadline_stopped' if time()>=args.deadline else 'time_cap_complete'; break
        # Uniform artist then uniform128frame start, with all28past context frames.
        batch=[]
        for _ in range(16):
            row=rng.choice(data['train']); start=rng.randrange(len(row['x'])-127); left=max(0,start-28)
            batch.append((row['x'][left:start+128],row['y'][start:start+128],start-left))
        padded=torch.zeros(16,156,256)
        for i,(values,_,_) in enumerate(batch): padded[i,:len(values)]=values
        logits=model(padded.cuda())
        selected=torch.stack([logits[i,offset:offset+128] for i,(_,_,offset) in enumerate(batch)])
        target=torch.stack([target for _,target,_ in batch]).cuda()
        optimizer.zero_grad(set_to_none=True)
        loss=torch.nn.functional.cross_entropy(selected.reshape(-1,40),target.reshape(-1),ignore_index=-1)
        if not torch.isfinite(loss): raise ValueError('Nonfinite dense CE; allignored windows are not silently hidden')
        loss.backward(); norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.))
        if not np.isfinite(norm): raise ValueError('Nonfinite dense gradient')
        optimizer.step(); completed=step
        if step%200==0:
            scores=validation(); seconds=elapsed+perf_counter()-started
            history.append({'step':step,'training_batch_ce':float(loss.detach()),'validation':scores,'elapsed_seconds':seconds})
            if scores['ce']<best: best=scores['ce']; save(output/'best.pt',seconds)
            save(latest,seconds); atomic_json(output/'progress.json',{'status':'running','history':history})
            print(json.dumps({'kind':kind,**history[-1]}),flush=True)
    if status!='complete': save(latest,elapsed+perf_counter()-started)
    result={'status':status,'kind':kind,'objective':'dense_phone_ce','plan_commit':'d472179','parameters':sum(p.numel() for p in model.parameters()),
        'completed_steps':completed,'history':history,'elapsed_training_seconds':elapsed+perf_counter()-started,
        'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated(),'selected_sha256':sha256(output/'best.pt'),
        'trainer_source_sha256':source_hash,'head_source_sha256':sha256(HERE/'muljam_head.py'),'feature_manifest_sha256':manifest_hash,
        'teacher_manifest_sha256':teacher_hash,'train_artists':64,'validation_artists':10,'classes':classes,'deadline_epoch':args.deadline,
        'supervision':'offline model-generated transition labels only; no human references; SPNignored','quality_claim':'silver frame agreement only'}
    atomic_json(output/'result.json',result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort',type=Path,default=HERE/'results/muljam-cohort-v1')
    parser.add_argument('--teacher',type=Path,default=HERE/'results/muljam-dense-teacher-v1')
    parser.add_argument('--output',type=Path,default=HERE/'results/muljam-dense-phone-v1')
    parser.add_argument('--deadline',type=float,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    atomic_json(args.output/'data-integrity.json',audit(args.cohort,HERE/'results/muljam-inventory-v1'))
    atomic_json(args.output/'head-contracts.json',[verify_contract(kind,'cuda') for kind in ('linear','temporal')])
    data,mean,scale,classes=load_data(args)
    for name in ('train_dense_phone.py','muljam_head.py','muljam-dense-phone-plan-v1.json'):
        path=args.output/name
        if path.exists() and sha256(path)!=sha256(HERE/name): raise ValueError('Frozen dense source changed')
        if not path.exists(): shutil.copyfile(HERE/name,path)
    for kind in ('linear','temporal'):
        if time()>=args.deadline: break
        fit(kind,args,data,mean,scale,classes)


if __name__=='__main__':
    with process_lock(HERE.parent/'streaming-alignment/results/gpu.lock'): main()
