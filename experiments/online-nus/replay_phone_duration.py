"""Received-PCM decoder validation or selected regression, no references read."""
import argparse
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter,time
import numpy as np
import torch
from prepare_muljam import HERE,ROOT,atomic_json,sha256
from replay_muljam_ctc import load_head
from bottleneck import Bottleneck
from phone_tracker import Filter,pronounce
from duration_phone import DurationFilter,line_log_probabilities,verify_duration
sys.path.insert(0,str(HERE.parent/'online-ctc'))
from acoustic import received_packets
from engine import audio_info
from recovery import append_event,process_lock


VARIANTS=('ctc_raw','hmm_raw','hmm_prior')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort',type=Path,default=HERE/'results/muljam-cohort-v1')
    parser.add_argument('--training',type=Path,default=HERE/'results/muljam-dense-phone-v1')
    parser.add_argument('--parameters',type=Path,default=HERE/'results/phone-duration-v1/parameters.json')
    parser.add_argument('--selection',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--deadline',type=float,required=True)
    args=parser.parse_args()
    for name in ('cohort','training','parameters','output'):
        setattr(args,name,getattr(args,name).resolve())
    if args.smoke and args.selection: raise ValueError('Smoke uses validation identities only')
    torch.set_num_threads(4)
    fit=json.loads(args.parameters.read_text())
    if fit['status']!='complete' or fit['feature_manifest_sha256']!=sha256(args.cohort/'features/manifest.json'):
        raise ValueError('Complete fixed duration parameters/features required')
    candidates=[(kind,variant) for kind in ('linear','temporal') for variant in VARIANTS]
    if args.selection:
        selection=json.loads(args.selection.read_text())
        if selection['parameters_sha256']!=sha256(args.parameters): raise ValueError('Selected parameters changed')
        chosen=selection['selected']; candidates=[(chosen['kind'],chosen['variant'])]
        if candidates[0] not in [(k,v) for k in ('linear','temporal') for v in VARIANTS]: raise ValueError('Unknown selected candidate')
        jobs=[]
        for identity in ('jam01','jam02','fresh03','fresh08','new01'):
            previous=json.loads((HERE/f'results/transition-map-causal-v2/original/{identity}/run.json').read_text())
            lyrics=Path(previous['lyrics']); jobs.append((identity,lyrics.with_name('audio.wav'),lyrics))
        mode='selected regression'
    else:
        cohort=json.loads((args.cohort/'selection.json').read_text())
        songs=[row for row in cohort['songs'] if row['split']=='valid']
        if len(songs)!=10 or {row['id'] for row in songs}!=set(fit['validation_ids_not_fitted']):
            raise ValueError('Fixed heldout artists differ')
        jobs=[(row['id'],args.cohort/'audio'/row['id']/'audio.wav',args.cohort/'audio'/row['id']/'lyrics.txt') for row in songs]
        mode='validation'
    if args.smoke: jobs=jobs[:1]; mode='smoke received12seconds, not song quality'
    args.output.mkdir(parents=True,exist_ok=True)
    source=args.output/'source'; source.mkdir(exist_ok=True)
    files=[HERE/name for name in ('replay_phone_duration.py','duration_phone.py','phone_tracker.py','replay_muljam_ctc.py','muljam_head.py',
            'bottleneck.py','launch_bottleneck.sh','mfcc-deterministic.conf','stream_bottleneck.cc','duration-phone-plan-v1.json')]
    files.append(HERE.parent/'online-ctc/acoustic.py')
    for original in files:
        target=source/original.name
        if target.exists() and sha256(target)!=sha256(original): raise ValueError('Frozen replay source changed; preserve this attempt')
        if not target.exists(): shutil.copyfile(original,target)
    raw=args.cohort/'features/original-bottleneck.raw'
    feature_model=json.loads((args.cohort/'features/model.json').read_text())
    feature_manifest=json.loads((args.cohort/'features/manifest.json').read_text())
    if feature_model['raw_sha256']!=sha256(raw) or feature_manifest['mfcc_config_sha256']!=sha256(HERE/'mfcc-deterministic.conf'):
        raise ValueError('Original model or deterministic preprocessing changed')
    models={}; checkpoints={}; head_load={}
    for kind in sorted({kind for kind,_ in candidates}):
        tick=perf_counter(); model,checkpoint,result=load_head(kind,args.training)
        if result['selected_sha256']!=fit['head_sha256'][kind] or checkpoint['classes']!=fit['classes']:
            raise ValueError('Fitted and replay head differ')
        models[kind]=model; checkpoints[kind]=checkpoint; head_load[kind]=perf_counter()-tick
    experiment={'mode':mode,'plan_commit':'1cb31ef','parameters_sha256':sha256(args.parameters),
                'feature_model_sha256':sha256(raw),'source_sha256':{p.name:sha256(p) for p in source.iterdir()},
                'selection_sha256':sha256(args.selection) if args.selection else None,
                'candidates':candidates,'jobs':[identity for identity,_,_ in jobs],
                'timing':'Shared actual acoustic/head service, separately measured candidate tracking; independent simulated service queues. Event disk logging excluded.',
                'frames_per_chunk':24,'stride':.24,'reference_annotations_read':False,'deadline_epoch':args.deadline}
    exp_path=args.output/'experiment.json'
    if exp_path.exists() and json.loads(exp_path.read_text())!=json.loads(json.dumps(experiment)):
        raise ValueError('Frozen replay identity/source changed')
    if not exp_path.exists(): atomic_json(exp_path,experiment)
    atomic_json(args.output/'contract.json',verify_duration())
    frozen=[]
    for identity,audio,lyrics in jobs:
        directories={(kind,variant):args.output/kind/variant/identity for kind,variant in candidates}
        if any(path.exists() for path in directories.values()):
            for (kind,variant),directory in directories.items():
                metadata=json.loads((directory/'run.json').read_text())
                if (metadata['status']!='complete' or metadata['events_sha256']!=sha256(directory/'events.jsonl')
                        or metadata['experiment_sha256']!=sha256(exp_path) or metadata['audio_sha256']!=sha256(audio)
                        or metadata['lyrics_sha256']!=sha256(lyrics)):
                    raise ValueError('Preserve incomplete/changed song before a new attempt')
        else:
            if time()>=args.deadline or shutil.disk_usage(args.output).free<3*1024**3: raise TimeoutError('Replay deadline/disk guard')
            lines=[line.strip() for line in lyrics.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
            tokens,line_ids,pronunciations=pronounce(lines,fit['classes'])
            trackers={}; states={kind:None for kind in models}; available={key:0. for key in candidates}
            metadata={}; sequence=0
            for key,directory in directories.items():
                directory.mkdir(parents=True)
                kind,variant=key
                trackers[key]=(Filter(tokens,line_ids,len(lines)) if variant=='ctc_raw' else
                    DurationFilter(tokens,line_ids,len(lines),fit['parameters'],fit['posterior_priors'][kind] if variant=='hmm_prior' else None))
                metadata[key]={'status':'running','kind':kind,'variant':variant,'mode':mode,'lyrics':str(lyrics),
                    'audio_info':audio_info(audio),'audio_sha256':sha256(audio),'lyrics_sha256':sha256(lyrics),
                    'head_sha256':fit['head_sha256'][kind],'head_load_seconds':head_load[kind],
                    'experiment_sha256':sha256(exp_path),'parameters_sha256':sha256(args.parameters),'frames_per_chunk':24,
                    'startup_scope':'worker/head readiness; Python/import cold start excluded; startup recorded separately',
                    'known_duration_input':False,'playback_delay':0,'reference_annotations_read':False}
                atomic_json(directory/'pronunciations.json',pronunciations)
                atomic_json(directory/'run.json',metadata[key])
            started=perf_counter()
            try:
                with Bottleneck(raw,args.output/f'{identity}-worker.log',args.deadline,frames=24) as worker:
                    for key in candidates: metadata[key]['startup_roundtrip_seconds']=worker.load_seconds
                    for endpoint,pcm,resample in received_packets(audio,.24):
                        if args.smoke and endpoint>12+1e-8: break
                        if time()>=args.deadline: raise TimeoutError('Replay deadline')
                        tick=perf_counter(); values,header=worker.push(pcm); acoustic=perf_counter()-tick
                        for kind,model in models.items():
                            tick=perf_counter(); checkpoint=checkpoints[kind]
                            if len(values):
                                normalized=(values-checkpoint['mean'])/checkpoint['scale']
                                with torch.inference_mode():
                                    logits,states[kind]=model.step(torch.from_numpy(normalized[None]),states[kind])
                                    log_probs=logits[0].log_softmax(-1).numpy()
                            else: log_probs=[]
                            head_seconds=perf_counter()-tick
                            for key in [key for key in candidates if key[0]==kind]:
                                tick=perf_counter(); tracker=trackers[key]
                                for offset,probabilities in enumerate(log_probs):
                                    frame_time=(header['first_frame']+offset)*.03
                                    if frame_time>endpoint+1e-9: raise ValueError('Future acoustic frame')
                                    tracker.step(probabilities,frame_time)
                                prediction=tracker.predict(endpoint)
                                if key[1]!='ctc_raw': prediction['reason']='duration_forward' if prediction['line_index'] is not None else 'uncertain_duration_forward'
                                probabilities=line_log_probabilities(tracker).tolist()
                                tracking=perf_counter()-tick
                                service=resample+acoustic+head_seconds+tracking
                                begin=max(endpoint,available[key]); available[key]=begin+service
                                append_event(directories[key]/'events.jsonl',{'sequence':sequence,'prefix_end':endpoint,'window_start':0.,'window_end':endpoint,
                                    'inference_start':begin,'inference_seconds':service,'service_seconds':service,'available_at':available[key],
                                    'queue_seconds':begin-endpoint,'acoustic_seconds':acoustic,'head_seconds':head_seconds,'tracking_seconds':tracking,
                                    'resample_seconds':resample,'new_frames':header['frames'],'line_log_probabilities':probabilities,
                                    'latest_feature_age':endpoint-(worker.frames-1)*.03 if worker.frames else None,**prediction})
                        sequence+=1
                    _,flush=worker.push(np.empty(0,dtype=np.float32),finish=True)
                    atomic_json(args.output/f'{identity}-flush.json',{**flush,'used_for_first_listen_predictions':False})
                for key,directory in directories.items():
                    metadata[key].update(status='complete',events=sequence,events_sha256=sha256(directory/'events.jsonl'),
                                         shared_processing_seconds=perf_counter()-started)
            except Exception as error:
                for value in metadata.values(): value.update(status='failed',error=f'{type(error).__name__}: {error}')
                raise
            finally:
                for key,directory in directories.items(): atomic_json(directory/'run.json',metadata[key])
            print(json.dumps({'id':identity,'candidates':len(candidates),'events':sequence,'processing_seconds':perf_counter()-started}),flush=True)
        for (kind,variant),directory in directories.items():
            frozen.append({'kind':kind,'variant':variant,'id':identity,'output':str(directory.relative_to(ROOT)),
                           'run_sha256':sha256(directory/'run.json'),'prediction_sha256':sha256(directory/'events.jsonl')})
        if sum(p.stat().st_size for p in args.output.rglob('*') if p.is_file())>256*1024**2:
            raise ValueError('Duration trial output cap; preserve all outputs')
    target=args.output/'frozen.json'
    if target.exists() and json.loads(target.read_text())!=frozen: raise ValueError('Frozen predictions changed')
    if not target.exists(): atomic_json(target,frozen)
    print(f'All{len(frozen)}predictions frozen; no timing references read',flush=True)


if __name__=='__main__':
    with process_lock(HERE.parent/'cached-alignment/results/legacy.lock'):
        with process_lock(HERE.parent/'streaming-alignment/results/gpu.lock'): main()
