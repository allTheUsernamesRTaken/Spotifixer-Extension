"""Fixed matched CTC head experiment on independent weak singing labels only."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import shutil
import sys
from time import perf_counter,time
import numpy as np
import torch

from prepare_muljam import HERE, atomic_json, sha256
from muljam_head import Head,verify_contract
from audit_muljam import audit
sys.path.insert(0,str(HERE.parent/'streaming-alignment'))
from recovery import process_lock


def distance(first,second):
    previous = list(range(len(second)+1))
    for i,left in enumerate(first,1):
        row = [i]
        for j,right in enumerate(second,1):
            row.append(min(row[-1]+1,previous[j]+1,previous[j-1]+(left!=right)))
        previous = row
    return previous[-1]


def examples(cohort):
    features = cohort/'features'
    manifest = json.loads((features/'manifest.json').read_text())
    plan = json.loads((cohort/'selection.json').read_text())
    if manifest.get('status') != 'complete' or manifest['selection_sha256'] != sha256(cohort/'selection.json'):
        raise ValueError('Complete frozen features required')
    if sha256(features/'standardization.npz') != manifest['standardization_sha256']:
        raise ValueError('Training standardization changed')
    with np.load(features/'standardization.npz') as stats:
        mean,scale = stats['mean'].astype(np.float32),stats['scale'].astype(np.float32)
    records = {'train':[],'valid':[]}
    artists = {'train':set(),'valid':set()}
    for identity,row in manifest['songs'].items():
        path = features/row['file']
        if sha256(path) != row['sha256'] or sha256(path.with_suffix('.json')) != row['crop_metadata_sha256']:
            raise ValueError('Frozen crop payload changed')
        metadata = json.loads(path.with_suffix('.json').read_text())
        artists[row['split']].add(row['artist_id'])
        with np.load(path) as arrays:
            for crop in metadata:
                values = (arrays[crop['key']].astype(np.float32)-mean)/scale
                target = np.asarray(crop['target'],dtype=np.int64)
                offset = crop['loss_offset']
                length = len(values)-offset
                minimum = len(target)+sum(a==b for a,b in zip(target,target[1:]))
                if not np.isfinite(values).all() or length < minimum or target.min() <= 0 or target.max() >= 40:
                    raise ValueError('Invalid fixed CTC training example')
                records[row['split']].append((torch.from_numpy(values),torch.from_numpy(target),offset,identity,crop['line']))
    if artists['train'] & artists['valid'] or len(artists['train']) != 64 or len(artists['valid']) != 10:
        raise ValueError('Artist-disjoint fixed split failed')
    if len(records['train']) != 1504 or len(records['valid']) != 318:
        raise ValueError('Fixed crop count differs from preregistered plan')
    return records,mean,scale,manifest,plan


def train(kind,args,records,mean,scale,manifest,plan):
    output = args.output/kind
    output.mkdir(parents=True,exist_ok=True)
    if (output/'result.json').exists():
        saved = json.loads((output/'result.json').read_text())
        if saved['status'] in ('complete','time_cap_complete'):
            if (saved['selected_sha256'] != sha256(output/'best.pt')
                    or saved['feature_manifest_sha256'] != sha256(args.cohort/'features/manifest.json')
                    or saved['trainer_source_sha256'] != sha256(__file__)):
                raise ValueError('Frozen completed model changed')
            print(json.dumps({'kind':kind,'reused_complete':True}),flush=True)
            return
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    rng = random.Random(0)
    head = Head(kind).cuda()
    optimizer = torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.01)
    ctc = torch.nn.CTCLoss(blank=0,reduction='none',zero_infinity=False)
    def batch_loss(batch):
        lengths = torch.tensor([len(row[0]) for row in batch],dtype=torch.long)
        padded = torch.zeros(len(batch),int(lengths.max()),256)
        for index,row in enumerate(batch): padded[index,:len(row[0])] = row[0]
        logits = head(padded.cuda())
        # Exclude each crop's retained past-only convolution context from CTC.
        offsets = [row[2] for row in batch]
        actual_lengths = lengths-torch.tensor(offsets)
        maximum = int(actual_lengths.max())
        selected = torch.stack([torch.nn.functional.pad(logits[index,offset:offset+int(actual_lengths[index])],
                                                       (0,0,0,maximum-int(actual_lengths[index]))) for index,offset in enumerate(offsets)])
        target_lengths = torch.tensor([len(row[1]) for row in batch],dtype=torch.long)
        targets = torch.cat([row[1] for row in batch]).cuda()
        probabilities = selected.log_softmax(-1).transpose(0,1)
        with torch.backends.cudnn.flags(enabled=False):
            loss = ctc(probabilities,targets,actual_lengths,target_lengths)/target_lengths.cuda()
        if not torch.isfinite(loss).all():
            raise ValueError('Nonfinite CTC loss; do not mask invalid labels with zero_infinity')
        return loss,selected,actual_lengths
    def validate():
        head.eval()
        total,errors,tokens,blanks,frames = 0.,0,0,0,0
        with torch.inference_mode():
            for first in range(0,len(records['valid']),16):
                batch = records['valid'][first:first+16]
                losses,logits,lengths = batch_loss(batch)
                total += float(losses.sum())
                for index,row in enumerate(batch):
                    decoded = logits[index,:int(lengths[index])].argmax(-1).cpu().tolist()
                    blanks += decoded.count(0); frames += len(decoded)
                    collapsed = [value for i,value in enumerate(decoded) if value and (i==0 or value!=decoded[i-1])]
                    target = row[1].tolist()
                    errors += distance(collapsed,target); tokens += len(target)
        head.train()
        return {'ctc_loss':total/len(records['valid']),'weak_phone_error_rate':errors/tokens,'blank_frame_fraction':blanks/frames}
    latest = output/'latest.pt'
    step,start_step,elapsed,best = 0,0,0.,float('inf')
    history = []
    def save(path,completed_step,seconds):
        temporary = path.with_suffix('.tmp')
        torch.save({'kind':kind,'model':head.state_dict(),'optimizer':optimizer.state_dict(),
                    'step':completed_step,'elapsed_training_seconds':seconds,'best_loss':best,'history':history,
                    'random_state':rng.getstate(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),
                    'mean':mean,'scale':scale,'classes':plan['classes'],
                    'features_manifest_sha256':sha256(args.cohort/'features/manifest.json'),
                    'head_source_sha256':sha256(HERE/'muljam_head.py'),'trainer_source_sha256':sha256(__file__)},temporary)
        temporary.replace(path)
    if latest.exists():
        previous = torch.load(latest,map_location='cpu',weights_only=False)  # Own local checkpoint only.
        if (previous['features_manifest_sha256'] != sha256(args.cohort/'features/manifest.json')
                or previous['head_source_sha256'] != sha256(HERE/'muljam_head.py')
                or previous['trainer_source_sha256'] != sha256(__file__)):
            raise ValueError('Cannot resume training with changed frozen source/features')
        head.load_state_dict(previous['model']); optimizer.load_state_dict(previous['optimizer'])
        start_step=previous['step']; elapsed=previous['elapsed_training_seconds']; best=previous['best_loss']; history=previous['history']
        rng.setstate(previous['random_state']); torch.set_rng_state(previous['torch_rng']); torch.cuda.set_rng_state(previous['cuda_rng'])
    else:
        initial = validate()
        best = initial['ctc_loss']
        history.append({'step':0,'validation':initial})
        save(output/'best.pt',0,0.)
        save(latest,0,0.)
        print(json.dumps({'kind':kind,'step':0,'validation':initial}),flush=True)
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    status = 'complete'
    completed_step = start_step
    for step in range(start_step+1,3001):
        if time() >= args.deadline or elapsed+perf_counter()-started >= 1800:
            status = 'deadline_stopped' if time() >= args.deadline else 'time_cap_complete'
            break
        optimizer.zero_grad(set_to_none=True)
        losses,_,_ = batch_loss(rng.sample(records['train'],16))
        loss = losses.mean(); loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(head.parameters(),5.))
        if not np.isfinite(norm): raise ValueError('Nonfinite gradient norm')
        optimizer.step()
        completed_step = step
        if step%200 == 0 or step==3000:
            scores = validate()
            seconds = elapsed+perf_counter()-started
            history.append({'step':step,'training_batch_loss':float(loss.detach()),'gradient_norm_before_clip':norm,'validation':scores,'elapsed_seconds':seconds})
            if scores['ctc_loss'] < best:
                best = scores['ctc_loss']; save(output/'best.pt',step,seconds)
            save(latest,step,seconds)
            atomic_json(output/'progress.json',{'kind':kind,'status':'running','history':history})
            print(json.dumps({'kind':kind,**history[-1]}),flush=True)
    if status != 'complete':
        save(latest,completed_step,elapsed+perf_counter()-started)
    result = {'status':status,'kind':kind,'plan_commit':'9370a57','selection_sha256':sha256(args.cohort/'selection.json'),
              'feature_manifest_sha256':sha256(args.cohort/'features/manifest.json'),'parameters':sum(p.numel() for p in head.parameters()),
              'training_supervision':'MulJam model-generated line text/times and cachedCMU; human references never read',
              'train_artists':64,'validation_artists':10,'train_crops':1504,'validation_crops':318,
              'history':history,'best_weak_validation_loss':best,'selected_sha256':sha256(output/'best.pt'),
              'elapsed_training_seconds':elapsed+perf_counter()-started,'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated(),
              'completed_steps':completed_step,'trainer_source_sha256':sha256(__file__),'head_source_sha256':sha256(HERE/'muljam_head.py'),
              'deadline_epoch':args.deadline,'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0),
              'quality_claim':'weak validation only; no causal timing accuracy established'}
    atomic_json(output/'result.json',result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort',type=Path,default=HERE/'results/muljam-cohort-v1')
    parser.add_argument('--output',type=Path,default=HERE/'results/muljam-ctc-v1')
    parser.add_argument('--deadline',type=float,required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True,exist_ok=True)
    atomic_json(args.output/'data-integrity.json',audit(args.cohort,HERE/'results/muljam-inventory-v1'))
    contracts = [verify_contract(kind,'cuda') for kind in ('linear','temporal')]
    atomic_json(args.output/'causal-head-contract.json',contracts)
    records,mean,scale,manifest,plan = examples(args.cohort)
    for name in ('train_muljam_ctc.py','muljam_head.py','muljam-ctc-plan-v1.json'):
        path = args.output/name
        if path.exists() and sha256(path) != sha256(HERE/name): raise ValueError('Preserved training source changed')
        if not path.exists(): shutil.copyfile(HERE/name,path)
    for kind in ('linear','temporal'):
        if time() >= args.deadline: break
        train(kind,args,records,mean,scale,manifest,plan)


if __name__ == '__main__':
    with process_lock(HERE.parent/'streaming-alignment/results/gpu.lock'):
        main()
