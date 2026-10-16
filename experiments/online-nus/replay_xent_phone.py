"""Actual received-PCM direct pretrained-phone replay; no references accepted."""
import argparse
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter,time
import numpy as np
from prepare_muljam import HERE,ROOT,atomic_json,sha256
from bottleneck import Bottleneck
from phone_tracker import Filter,pronounce,verify_forward
sys.path.insert(0,str(HERE.parent/'online-ctc'))
from acoustic import received_packets
from engine import audio_info
from recovery import append_event,process_lock


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,default=HERE/'results/xent-phone-v1')
    parser.add_argument('--output',type=Path,default=HERE/'results/xent-phone-causal-v1')
    parser.add_argument('--deadline',type=float,required=True)
    parser.add_argument('--frames',type=int,choices=(24,60),default=60)
    args=parser.parse_args()
    args.model=args.model.resolve(); args.output=args.output.resolve()
    verification=json.loads((args.model/'receipt.json').read_text())
    if not verification['passed'] or verification['raw_sha256']!=sha256(args.model/'xent.raw') or verification['map_sha256']!=sha256(args.model/'pdf-map.txt'):
        raise ValueError('Verified unchanged model/map required')
    labels=json.loads((args.model/'mapping.json').read_text())['classes']
    args.output.mkdir(parents=True,exist_ok=True)
    atomic_json(args.output/'forward-contract.json',verify_forward())
    frozen=[]
    for name in ('jam01','jam02','fresh03','fresh08','new01'):
        output=args.output/name
        if output.exists():
            metadata=json.loads((output/'run.json').read_text())
            if (metadata['status']!='complete' or metadata['events_sha256']!=sha256(output/'events.jsonl')
                    or metadata['model_sha256']!=verification['raw_sha256'] or metadata.get('frames_per_chunk',60)!=args.frames):
                raise FileExistsError('Preserve partial/changed output before another attempt')
        else:
            previous=json.loads((HERE/f'results/transition-map-causal-v2/original/{name}/run.json').read_text())
            lyrics=Path(previous['lyrics']); audio=lyrics.with_name('audio.wav')
            output.mkdir(parents=True); source=output/'source'; source.mkdir()
            for filename in ('replay_xent_phone.py','bottleneck.py','phone_tracker.py','stream_bottleneck.cc','launch_xent_phone.sh','mfcc-deterministic.conf','xent-phone-plan-v1.json'):
                shutil.copyfile(HERE/filename,source/filename)
            if args.frames == 24:
                shutil.copyfile(HERE/'dense-cadence-amendment-v1.json',source/'dense-cadence-amendment-v1.json')
            lines=[line.strip() for line in lyrics.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
            tokens,line_ids,pronunciations=pronounce(lines,labels)
            tracker=Filter(tokens,line_ids,len(lines))
            atomic_json(output/'pronunciations.json',pronunciations)
            metadata={'status':'running','mode':'received-PCM pretrained5448state->40basephone logsum and fixed direct phoneme filter',
                      'audio_info':audio_info(audio),'audio_sha256':sha256(audio),'lyrics':str(lyrics.resolve()),'lyrics_sha256':sha256(lyrics),
                      'model_sha256':verification['raw_sha256'],'map_sha256':verification['map_sha256'],
                      'verification_sha256':sha256(args.model/'receipt.json'),'plan_commit':'edc23a6','stride':.24,
                      'source_sha256':{p.name:sha256(p) for p in source.iterdir()},'deadline_epoch':args.deadline,'reference_labels_read':False,
                      'startup_scope':'worker readiness; Python/import cold start excluded','frames_per_chunk':args.frames}
            atomic_json(output/'run.json',metadata)
            sequence,previous_available=0,0.
            started=perf_counter()
            try:
                with Bottleneck(args.model/'xent.raw',output/'worker.log',args.deadline,pdf_map=args.model/'pdf-map.txt',frames=args.frames) as worker:
                    metadata['startup_roundtrip_seconds']=worker.load_seconds
                    for endpoint,pcm,resample in received_packets(audio,.24):
                        if time()>=args.deadline: raise TimeoutError('Work deadline')
                        tick=perf_counter(); probabilities,header=worker.push(pcm); acoustic=perf_counter()-tick
                        tick=perf_counter()
                        for index,frame in enumerate(probabilities):
                            frame_time=(header['first_frame']+index)*.03
                            if frame_time>endpoint+1e-9: raise ValueError('Future acoustic frame')
                            tracker.step(frame,frame_time)
                        prediction=tracker.predict(endpoint); tracking=perf_counter()-tick
                        service=acoustic+tracking+resample
                        start=max(endpoint,previous_available); previous_available=start+service
                        append_event(output/'events.jsonl',{'sequence':sequence,'prefix_end':endpoint,'window_start':0.,'window_end':endpoint,
                            'inference_start':start,'inference_seconds':service,'service_seconds':service,'available_at':previous_available,
                            'queue_seconds':start-endpoint,'acoustic_seconds':acoustic,'tracking_seconds':tracking,'resample_seconds':resample,
                            'new_frames':header['frames'],'latest_feature_age':endpoint-(worker.frames-1)*.03 if worker.frames else None,**prediction})
                        sequence+=1
                    _,flush=worker.push(np.empty(0,dtype=np.float32),finish=True)
                    atomic_json(output/'flush.json',{**flush,'used_for_first_listen_predictions':False})
                metadata.update(status='complete',events=sequence,processing_seconds=perf_counter()-started,events_sha256=sha256(output/'events.jsonl'))
            except Exception as error:
                metadata.update(status='failed',error=f'{type(error).__name__}: {error}'); raise
            finally: atomic_json(output/'run.json',metadata)
            print(json.dumps({'id':name,'events':sequence,'processing_seconds':metadata['processing_seconds']}),flush=True)
        frozen.append({'id':name,'output':str(output.relative_to(ROOT)),'run_sha256':sha256(output/'run.json'),'prediction_sha256':sha256(output/'events.jsonl')})
    path=args.output/'frozen.json'
    if path.exists() and json.loads(path.read_text())!=frozen: raise ValueError('Frozen predictions changed')
    if not path.exists(): atomic_json(path,frozen)
    print('All five direct phoneme predictions frozen before scoring',flush=True)


if __name__=='__main__':
    with process_lock(HERE.parent/'cached-alignment/results/legacy.lock'): main()
