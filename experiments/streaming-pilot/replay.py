"""Received-PCM replay with measured startup, acoustic/tracker cost and queue.

Model receives packets only. No references, vocal stems or cached timestamps are
accepted. This is a replay harness, not authenticated Spotify/live service proof.
"""
import argparse
import json
from pathlib import Path
import shutil
from time import perf_counter,time
import wave
import numpy as np
import torch
from data import HERE, ROOT, atomic_json, sha256
from model import Acoustic, ReceivedStream, PACKET, WINDOW, STRIDE
from tracker import Tracker
from recovery import append_event, process_lock, utc_now


def replay(args):
    if time()>=args.deadline:
        raise TimeoutError('Work-period deadline')
    args.output.mkdir(parents=True,exist_ok=False)
    source=args.output/'source';source.mkdir()
    names=['replay.py','model.py','tracker.py','corpus.py','incremental_model.py']
    for name in names: shutil.copyfile(HERE/name,source/name)
    with wave.open(str(args.audio)) as handle:
        if (handle.getframerate(),handle.getnchannels(),handle.getsampwidth())!=(16000,1,2):
            raise ValueError('Replay requires exact normalized PCM16 mono 16 kHz capture format')
        duration=handle.getnframes()/16000
    lyrics=[line.strip() for line in args.lyrics.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    started=perf_counter()
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=False)  # Own local fit only.
    architecture=state['contract'].get('architecture','windowed')
    if architecture=='incremental':
        from incremental_model import IncrementalAcoustic,IncrementalStream
        model=IncrementalAcoustic().cuda().eval();stream=IncrementalStream(model,'cuda',right_context=args.right_context)
    elif architecture=='windowed':
        model=Acoustic('scratch').cuda().eval();stream=ReceivedStream(model,'cuda',right_context=args.right_context)
    else:raise ValueError('Unknown checkpoint architecture')
    model.load_state_dict(state['model'])
    tracker=Tracker(lyrics)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    ready=perf_counter()-started
    run={'schema':1,'status':'running','started_at':utc_now(),'mode':'causal received-packet replay; not live browser',
         'checkpoint_sha256':sha256(args.checkpoint),'training_contract':state['contract'],
         'audio':str(args.audio.resolve()),'audio_sha256':sha256(args.audio),
         'lyrics':str(args.lyrics.resolve()),'lyrics_sha256':sha256(args.lyrics),
         'audio_info':{'duration_seconds':duration},'source_sha256':{name:sha256(source/name) for name in names},
         'right_context_seconds':args.right_context,'readiness_seconds':ready,'final_partial_packet_policy':'unprocessed; remains in scoring denominator',
         'architecture':architecture,
         'acoustic_history':('cached GRU state since reset; bounded CNN tails' if architecture=='incremental'
                             else 'recomputed received window, at most8seconds'),
         'limitations':'no network/browser/capture overhead; no quality evidence without independently reviewed references'}
    atomic_json(args.output/'run.json',run)
    previous=ready;events=0;received=0
    with wave.open(str(args.audio)) as handle:
        while True:
            tick=perf_counter();raw=handle.readframes(PACKET)
            if len(raw)!=PACKET*2: break
            if time()>=args.deadline:
                run['status']='deadline_stopped';break
            endpoint=(received+PACKET)/16000
            if args.max_seconds and endpoint>args.max_seconds: break
            received+=PACKET
            packet=np.frombuffer(raw,dtype='<i2').astype(np.float32)/32768
            preprocess=perf_counter()-tick
            tick=perf_counter()
            probabilities,voice,times=stream.accept(packet)
            torch.cuda.synchronize();acoustic=perf_counter()-tick
            tick=perf_counter()
            prediction=tracker.accept(probabilities.numpy(),voice.numpy(),times.numpy(),endpoint)
            tracking=perf_counter()-tick
            service=preprocess+acoustic+tracking
            inference_start=max(endpoint,previous)
            available=inference_start+service
            history_start=0. if architecture=='incremental' else max(0,(received-WINDOW)//STRIDE*STRIDE)/16000
            event={'sequence':events,'prefix_end':endpoint,'window_start':history_start,
                   'window_end':endpoint,'inference_start':inference_start,'inference_seconds':acoustic,
                   'preprocess_seconds':preprocess,'tracking_seconds':tracking,'service_seconds':service,
                   'queue_seconds':inference_start-endpoint,'available_at':available,**prediction,
                   'latest_acoustic_time':float(times[-1]) if len(times) else None}
            append_event(args.output/'events.jsonl',event)
            previous=available;events+=1
    run.update(status='complete' if run['status']=='running' and not args.max_seconds else run['status'],
               finished_at=utc_now(),events=events,received_seconds=received/16000,
               peak_gpu_bytes=torch.cuda.max_memory_allocated(),events_sha256=sha256(args.output/'events.jsonl'))
    if args.max_seconds and run['status']=='running': run['status']='partial_smoke'
    atomic_json(args.output/'run.json',run)
    print(json.dumps({key:run[key] for key in ('status','events','received_seconds','readiness_seconds','peak_gpu_bytes')}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audio',type=Path,required=True)
    parser.add_argument('--lyrics',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--right-context',type=float,default=.24)
    parser.add_argument('--max-seconds',type=float)
    parser.add_argument('--deadline',type=float,required=True)
    args=parser.parse_args()
    with process_lock(ROOT/'experiments/streaming-alignment/results/gpu.lock'):
        replay(args)
