"""Freeze trained-head causal predictions from received PCM before evaluation."""
import argparse
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter,time
import numpy as np
import torch
from prepare_muljam import HERE,ROOT,atomic_json,sha256
from bottleneck import Bottleneck
from muljam_head import Head
from phone_tracker import Filter,pronounce,verify_forward
sys.path.insert(0,str(HERE.parent/'online-ctc'))
from acoustic import received_packets
from engine import audio_info
from recovery import append_event,process_lock


def load_head(kind,training):
    directory = training/kind
    result = json.loads((directory/'result.json').read_text())
    if result['status'] not in ('complete','time_cap_complete') or result['selected_sha256']!=sha256(directory/'best.pt'):
        raise ValueError('Complete fixed trained head required')
    checkpoint = torch.load(directory/'best.pt',map_location='cpu',weights_only=False)  # Own local artifact.
    model = Head(kind,len(checkpoint['classes'])).eval()
    model.load_state_dict(checkpoint['model'])
    return model,checkpoint,result


def verify_trained_heads(training,cohort,output):
    # No reference files or benchmark audio enter this parity check.
    feature_manifest = json.loads((cohort/'features/manifest.json').read_text())
    row = next(row for row in feature_manifest['songs'].values() if row['split']=='valid')
    with np.load(cohort/'features'/row['file']) as values:
        fixture = values[values.files[0]].astype(np.float32)
    receipts = []
    for kind in ('linear','temporal'):
        cpu,checkpoint,_ = load_head(kind,training)
        normalized = (fixture-checkpoint['mean'])/checkpoint['scale']
        data = torch.from_numpy(normalized[None])
        gpu = Head(kind).cuda().eval(); gpu.load_state_dict(checkpoint['model'])
        with torch.inference_mode():
            expected = cpu(data)
            actual = gpu(data.cuda()).cpu()
            error = float((actual-expected).abs().max())
            if error>1e-4: raise ValueError('Selected CPU/GPU head parity failed')
            boundary = max(1,len(fixture)//2)
            changed = data.clone(); changed[:,boundary:]+=100
            future_error = float((cpu(changed)[:,:boundary]-expected[:,:boundary]).abs().max())
            pieces,state = [],None
            for first in range(0,len(fixture),7):
                logits,state=cpu.step(data[:,first:first+7],state); pieces.append(logits)
            packet_error=float((torch.cat(pieces,dim=1)-expected).abs().max())
            if future_error!=0 or packet_error>1e-4: raise ValueError('Selected head temporal contract failed')
        receipts.append({'kind':kind,'cpu_gpu_max_logit_error':error,'future_replacement_max_error':future_error,
                         'packet_full_max_logit_error':packet_error,'selected_step':checkpoint['step'],
                         'selected_sha256':sha256(training/kind/'best.pt')})
        del gpu
    torch.cuda.empty_cache()
    atomic_json(output/'trained-parity.json',receipts)
    return receipts


def replay(name,kind,args,raw):
    output = args.output/kind/name
    head_load_started=perf_counter()
    model,checkpoint,training_result = load_head(kind,args.training)
    head_load_seconds=perf_counter()-head_load_started
    previous = json.loads((HERE/f'results/transition-map-causal-v2/original/{name}/run.json').read_text())
    lyrics = Path(previous['lyrics']); audio = lyrics.with_name('audio.wav')
    if output.exists():
        metadata = json.loads((output/'run.json').read_text())
        if (metadata.get('status')=='complete' and metadata['head_sha256']==sha256(args.training/kind/'best.pt')
                and metadata['events_sha256']==sha256(output/'events.jsonl') and metadata.get('frames_per_chunk',60)==args.frames):
            return metadata
        raise FileExistsError('Preserve partial replay before retrying in a new output')
    output.mkdir(parents=True)
    source=output/'source'; source.mkdir()
    for filename in ('replay_muljam_ctc.py','bottleneck.py','launch_bottleneck.sh','stream_bottleneck.cc','muljam_head.py','phone_tracker.py','muljam-decoder-plan-v1.json','mfcc-deterministic.conf'):
        shutil.copyfile(HERE/filename,source/filename)
    if args.frames == 24:
        shutil.copyfile(HERE/'dense-cadence-amendment-v1.json',source/'dense-cadence-amendment-v1.json')
    lines=[line.strip() for line in lyrics.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    tokens,line_ids,pronunciations=pronounce(lines,checkpoint['classes'])
    tracker=Filter(tokens,line_ids,len(lines))
    atomic_json(output/'pronunciations.json',pronunciations)
    mean=np.asarray(checkpoint['mean'],dtype=np.float32); scale=np.asarray(checkpoint['scale'],dtype=np.float32)
    objective=checkpoint.get('objective','line_ctc')
    metadata={'status':'running','mode':'causal received-PCM original NUS bottleneck plus independent weak '+objective+' head',
              'training_objective':objective,
              'kind':kind,'lyrics':str(lyrics.resolve()),'lyrics_sha256':sha256(lyrics),'audio_sha256':sha256(audio),'audio_info':audio_info(audio),
              'head_sha256':sha256(args.training/kind/'best.pt'),'feature_model_sha256':sha256(raw),
              'source_sha256':{path.name:sha256(path) for path in source.iterdir()},'training_result_sha256':sha256(args.training/kind/'result.json'),
              'plan_commit':training_result['plan_commit'],'decoder_plan_commit':'acce2f9','deadline_epoch':args.deadline,
              'reference_role':'none read; separately evaluate only after all10predictions frozen',
              'stride':.24,'known_duration_input':False,'playback_delay':0}
    metadata['frames_per_chunk']=args.frames
    metadata.update(head_load_seconds=head_load_seconds,startup_scope='model/head worker startup; Python/import cold start excluded',
                    acoustic_buffering='actual latest ready feature age recorded per packet, separately from compute/backlog')
    atomic_json(output/'run.json',metadata)
    state,previous_available,sequence=None,0.,0
    started=perf_counter()
    try:
        with Bottleneck(raw,output/'worker.log',args.deadline,frames=args.frames) as worker:
            metadata['startup_roundtrip_seconds']=worker.load_seconds
            atomic_json(output/'run.json',metadata)
            for endpoint,pcm,resample_seconds in received_packets(audio,.24):
                if time()>=args.deadline: raise TimeoutError('Work deadline')
                tick=perf_counter()
                values,header=worker.push(pcm)
                acoustic_seconds=perf_counter()-tick
                tick=perf_counter()
                if len(values):
                    with torch.inference_mode():
                        logits,state=model.step(torch.from_numpy(((values-mean)/scale)[None]),state)
                        log_probs=logits[0].log_softmax(-1).numpy()
                    for number,frame in enumerate(log_probs):
                        acoustic_time=(header['first_frame']+number)*.03
                        if acoustic_time>endpoint+1e-9: raise ValueError('Acoustic frame from future PCM')
                        tracker.step(frame,acoustic_time)
                prediction=tracker.predict(endpoint)
                tracking_seconds=perf_counter()-tick
                service=acoustic_seconds+tracking_seconds+resample_seconds
                start=max(endpoint,previous_available); previous_available=start+service
                append_event(output/'events.jsonl',{'sequence':sequence,'prefix_end':endpoint,'window_start':0.,'window_end':endpoint,
                    'inference_start':start,'inference_seconds':service,'service_seconds':service,
                    'queue_seconds':start-endpoint,'available_at':previous_available,'acoustic_seconds':acoustic_seconds,
                    'head_tracking_seconds':tracking_seconds,'resample_seconds':resample_seconds,
                    'first_new_frame':header['first_frame'],'new_frames':header['frames'],
                    'latest_feature_time':(worker.frames-1)*.03 if worker.frames else None,
                    'latest_feature_age':endpoint-(worker.frames-1)*.03 if worker.frames else None,**prediction})
                sequence+=1
            _,flush=worker.push(np.empty(0,dtype=np.float32),finish=True)
            # Do not apply endpoint/EOF padding as a first-listen prediction.
            atomic_json(output/'flush.json',{**flush,'used_for_first_listen_predictions':False})
        metadata.update(status='complete',events=sequence,processing_seconds=perf_counter()-started,
                        events_sha256=sha256(output/'events.jsonl'))
    except Exception as error:
        metadata.update(status='failed',error=f'{type(error).__name__}: {error}')
        raise
    finally:
        atomic_json(output/'run.json',metadata)
    print(json.dumps({'kind':kind,'id':name,'events':sequence,'processing_seconds':metadata['processing_seconds']}),flush=True)
    return metadata


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training',type=Path,default=HERE/'results/muljam-ctc-v1')
    parser.add_argument('--cohort',type=Path,default=HERE/'results/muljam-cohort-v1')
    parser.add_argument('--output',type=Path,default=HERE/'results/muljam-causal-v1')
    parser.add_argument('--deadline',type=float,required=True)
    parser.add_argument('--frames',type=int,choices=(24,60),default=60)
    args=parser.parse_args()
    args.training=args.training.resolve(); args.cohort=args.cohort.resolve(); args.output=args.output.resolve()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True,exist_ok=True)
    atomic_json(args.output/'forward-contract.json',verify_forward())
    parity=verify_trained_heads(args.training,args.cohort,args.output)
    raw=args.cohort/'features/original-bottleneck.raw'
    metadata=json.loads((args.cohort/'features/model.json').read_text())
    if metadata['raw_sha256']!=sha256(raw): raise ValueError('Feature model changed')
    features=json.loads((args.cohort/'features/manifest.json').read_text())
    if features['mfcc_config_sha256']!=sha256(HERE/'mfcc-deterministic.conf'):
        raise ValueError('Training/inference preprocessing mismatch')
    frozen=[]
    for kind in ('linear','temporal'):
        for name in ('jam01','jam02','fresh03','fresh08','new01'):
            result=replay(name,kind,args,raw)
            directory=args.output/kind/name
            frozen.append({'kind':kind,'id':name,'output':str(directory.relative_to(ROOT)),
                           'run_sha256':sha256(directory/'run.json'),'prediction_sha256':sha256(directory/'events.jsonl')})
    path=args.output/'frozen.json'
    if path.exists() and json.loads(path.read_text())!=frozen: raise ValueError('Previously frozen predictions changed')
    if not path.exists(): atomic_json(path,frozen)
    print('All ten causal predictions frozen before reference evaluation',flush=True)


if __name__=='__main__':
    with process_lock(HERE.parent/'cached-alignment/results/legacy.lock'):
        with process_lock(HERE.parent/'streaming-alignment/results/gpu.lock'):
            main()
