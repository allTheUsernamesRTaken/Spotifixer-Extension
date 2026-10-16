"""Fit dynamics and mean posterior priors on64model-labeled training artists."""
import argparse
from collections import Counter
from itertools import groupby
import json
from pathlib import Path
import shutil
import sys
from time import time,perf_counter
import numpy as np
import torch
from prepare_muljam import HERE,ROOT,atomic_json,sha256
from train_dense_phone import load_data
from replay_muljam_ctc import load_head
from duration_phone import verify_duration
sys.path.insert(0,str(HERE.parent/'streaming-alignment'))
from recovery import process_lock


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort',type=Path,default=HERE/'results/muljam-cohort-v1')
    parser.add_argument('--teacher',type=Path,default=HERE/'results/muljam-dense-teacher-v1')
    parser.add_argument('--training',type=Path,default=HERE/'results/muljam-dense-phone-v1')
    parser.add_argument('--output',type=Path,default=HERE/'results/phone-duration-v1')
    parser.add_argument('--deadline',type=float,required=True)
    args=parser.parse_args(); args.output=args.output.resolve(); args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4); started=perf_counter()
    source=args.output/'source'; source.mkdir()
    for name in ('fit_phone_duration.py','duration_phone.py','duration-phone-plan-v1.json','train_dense_phone.py','muljam_head.py','replay_muljam_ctc.py','phone_tracker.py'):
        shutil.copyfile(HERE/name,source/name)
    atomic_json(args.output/'contract.json',verify_duration())
    data,mean,scale,classes=load_data(args)
    counts=Counter(); episodes=Counter(); leading_frames=0; leading_episodes=0
    interior_frames=0; interior_episodes=0; opportunities=0
    for row in data['train']:
        values=row['y'].numpy().tolist(); runs=[(k,len(list(g))) for k,g in groupby(values)]
        counts.update(x for x in values if x>=0); episodes.update(k for k,_ in runs if k>0)
        if runs[0][0]==0: leading_frames+=runs[0][1]; leading_episodes+=1
        for index,(label,frames) in enumerate(runs):
            if label==0 and 0<index<len(runs)-1 and runs[index-1][0]>0 and runs[index+1][0]>0:
                interior_frames+=frames; interior_episodes+=1
            if label>0 and index<len(runs)-1:
                following=runs[index+1][0]
                if following>0 or (following==0 and index+2<len(runs) and runs[index+2][0]>0): opportunities+=1
    stay=[(interior_frames-interior_episodes+1)/(interior_frames+2)]
    stay.extend((counts[k]-episodes[k]+1)/(counts[k]+2) for k in range(1,len(classes)))
    parameters={'phone_stay':stay,'leading_background_stay':(leading_frames-leading_episodes+1)/(leading_frames+2),
                'initial_background_probability':(leading_episodes+1)/(len(data['train'])+2),
                'gap_probability':(interior_episodes+1)/(opportunities+2)}
    priors={}; head_hashes={}
    for kind in ('linear','temporal'):
        if time()>=args.deadline: raise TimeoutError('Fitting deadline')
        model,checkpoint,result=load_head(kind,args.training); model.cuda()
        if (checkpoint['classes']!=classes or checkpoint['features_manifest_sha256']!=sha256(args.cohort/'features/manifest.json')
                or checkpoint['teacher_manifest_sha256']!=sha256(args.teacher/'manifest.json')
                or not np.array_equal(checkpoint['mean'],mean) or not np.array_equal(checkpoint['scale'],scale)):
            raise ValueError('Head/cohort/teacher normalization differs')
        artist_means=[]
        with torch.inference_mode():
            for row in data['train']:
                total=torch.zeros(len(classes),dtype=torch.float64)
                for first in range(0,len(row['x']),512):
                    if time()>=args.deadline: raise TimeoutError('Fitting deadline')
                    left=max(0,first-28); end=min(len(row['x']),first+512)
                    probabilities=model(row['x'][left:end][None].cuda())[0,first-left:].softmax(-1)
                    total+=probabilities.double().sum(0).cpu()
                artist_means.append(total.numpy()/len(row['x']))
        values=np.maximum(np.mean(artist_means,axis=0),1e-8); values/=values.sum()
        priors[kind]=values.tolist(); head_hashes[kind]=result['selected_sha256']
        del model; torch.cuda.empty_cache()
    receipt={'status':'complete','plan_commit':'1cb31ef','fitting_role':'64training artists only; model-generated frames, never human annotations',
             'training_ids':[row['id'] for row in data['train']],'validation_ids_not_fitted':[row['id'] for row in data['valid']],
             'classes':classes,'parameters':parameters,'posterior_priors':priors,'head_sha256':head_hashes,
             'teacher_manifest_sha256':sha256(args.teacher/'manifest.json'),'feature_manifest_sha256':sha256(args.cohort/'features/manifest.json'),
             'frame_counts':dict(counts),'speech_episode_counts':dict(episodes),'leading_frames':leading_frames,
             'leading_episodes':leading_episodes,'interior_frames':interior_frames,'interior_episodes':interior_episodes,
             'gap_opportunities':opportunities,'elapsed_seconds':perf_counter()-started,'deadline_epoch':args.deadline,
             'source_sha256':{p.name:sha256(p) for p in source.iterdir()},
             'limitation':'Basephone run-length encoding merges adjacent identical-phone instances; weak teacher labels may be wrong'}
    atomic_json(args.output/'parameters.json',receipt)
    print(json.dumps({'status':'complete','seconds':receipt['elapsed_seconds'],'parameters':parameters}),flush=True)


if __name__=='__main__':
    with process_lock(HERE.parent/'streaming-alignment/results/gpu.lock'): main()
