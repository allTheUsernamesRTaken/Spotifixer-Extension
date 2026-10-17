"""Received-PCM replay with measured startup, acoustic/tracker cost and queue.

Model receives packets only. No references, vocal stems or cached timestamps are
accepted. This is a replay harness, not authenticated Spotify/live service proof.
"""
import argparse
import json
import math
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


def received_packets(handle,architecture,max_seconds=None):
    """Incremental accepts the actual final tail; legacy windowed stays exact."""
    if architecture not in ('windowed','incremental','mel','emformer'):raise ValueError('Unknown architecture')
    if max_seconds is not None and (not math.isfinite(max_seconds) or max_seconds<=0):
        raise ValueError('Invalid replay limit')
    limit=round(max_seconds*16000) if max_seconds is not None else None
    received=0
    while limit is None or received<limit:
        count=PACKET if limit is None else min(PACKET,limit-received)
        if architecture=='windowed' and count<PACKET:break
        raw=handle.readframes(count)
        if not raw or architecture=='windowed' and len(raw)!=PACKET*2:break
        received+=len(raw)//2
        yield raw


def replay(args):
    if time()>=args.deadline:
        raise TimeoutError('Work-period deadline')
    args.output.mkdir(parents=True,exist_ok=False)
    source=args.output/'source';source.mkdir()
    names=['replay.py','model.py','tracker.py','corpus.py','incremental_model.py','mel_model.py','emformer_model.py']
    for name in names: shutil.copyfile(HERE/name,source/name)
    with wave.open(str(args.audio)) as handle:
        if (handle.getframerate(),handle.getnchannels(),handle.getsampwidth())!=(16000,1,2):
            raise ValueError('Replay requires exact normalized PCM16 mono 16 kHz capture format')
        duration=handle.getnframes()/16000
    lyrics=[line.strip() for line in args.lyrics.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    started=perf_counter()
    checkpoint=args.output/'checkpoint.pt'
    shutil.copyfile(args.checkpoint,checkpoint)
    checkpoint_hash=sha256(checkpoint)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)  # Own local fit only.
    architecture=state['contract'].get('architecture','windowed')
    right_context=args.right_context if args.right_context is not None else (.24 if architecture=='windowed' else .04 if architecture=='emformer' else 0.)
    device=getattr(args,'device','cuda')
    if architecture=='emformer':
        if args.right_context not in (None,.04):raise ValueError('Emformer has fixed40ms right blocks, not configurable release delay')
        from emformer_model import EmformerAcoustic,EmformerStream
        model=EmformerAcoustic(initialization='scratch').to(device).eval();stream=EmformerStream(model,device)
    elif architecture in ('incremental','mel'):
        from incremental_model import IncrementalAcoustic,IncrementalStream
        if architecture=='mel':
            from mel_model import MelAcoustic
            model=MelAcoustic()
        else:model=IncrementalAcoustic()
        model=model.to(device).eval();stream=IncrementalStream(model,device,right_context=right_context)
    elif architecture=='windowed':
        model=Acoustic('scratch').to(device).eval();stream=ReceivedStream(model,device,right_context=right_context)
    else:raise ValueError('Unknown checkpoint architecture')
    model.load_state_dict(state['model'])
    tracker=Tracker(lyrics)
    if device=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    ready=perf_counter()-started
    run={'schema':1,'status':'running','started_at':utc_now(),'mode':'causal received-packet replay; not live browser',
         'checkpoint_sha256':checkpoint_hash,'checkpoint_source':str(args.checkpoint.resolve()),
         'checkpoint_step':state.get('step'),'training_contract':state['contract'],'device':device,
         'audio':str(args.audio.resolve()),'audio_sha256':sha256(args.audio),
         'lyrics':str(args.lyrics.resolve()),'lyrics_sha256':sha256(args.lyrics),
         'audio_info':{'duration_seconds':duration},'source_sha256':{name:sha256(source/name) for name in names},
         'right_context_seconds':right_context,'readiness_seconds':ready,
         'block_context':{'main_seconds':.16,'right_seconds':.04,'spectral_right_seconds':.0125} if architecture=='emformer' else None,
         'final_partial_packet_policy':'unprocessed; remains in scoring denominator' if architecture=='windowed' else 'received and processed',
         'architecture':architecture,
         'acoustic_history':('cached bounded attention keys/values since reset' if architecture=='emformer'
                             else 'recomputed received window, at most8seconds' if architecture=='windowed'
                             else 'cached GRU state since reset; bounded frontend tails'),
         'limitations':'no network/browser/capture overhead; no quality evidence without independently reviewed references'}
    atomic_json(args.output/'run.json',run)
    (args.output/'events.jsonl').touch(exist_ok=False)
    previous=ready;events=0;received=0;observations=[]
    with wave.open(str(args.audio)) as handle:
        packets=received_packets(handle,architecture,args.max_seconds)
        while True:
            tick=perf_counter();raw=next(packets,None)
            if raw is None:break
            if time()>=args.deadline:
                run['status']='deadline_stopped';break
            received+=len(raw)//2;endpoint=received/16000
            packet=np.frombuffer(raw,dtype='<i2').astype(np.float32)/32768
            preprocess=perf_counter()-tick
            tick=perf_counter()
            probabilities,voice,times=stream.accept(packet)
            if device=='cuda':torch.cuda.synchronize()
            acoustic=perf_counter()-tick
            if getattr(args,'save_emissions',False):
                observations.append((probabilities.numpy(),voice.numpy(),times.numpy()))
            tick=perf_counter()
            prediction=tracker.accept(probabilities.numpy(),voice.numpy(),times.numpy(),endpoint)
            tracking=perf_counter()-tick
            service=preprocess+acoustic+tracking
            inference_start=max(endpoint,previous)
            available=inference_start+service
            history_start=max(0,(received-WINDOW)//STRIDE*STRIDE)/16000 if architecture=='windowed' else 0.
            event={'sequence':events,'prefix_end':endpoint,'window_start':history_start,
                   'window_end':endpoint,'inference_start':inference_start,'inference_seconds':acoustic,
                   'preprocess_seconds':preprocess,'tracking_seconds':tracking,'service_seconds':service,
                   'queue_seconds':inference_start-endpoint,'available_at':available,**prediction,
                   'latest_acoustic_time':float(times[-1]) if len(times) else None}
            append_event(args.output/'events.jsonl',event)
            previous=available;events+=1
    run.update(status='complete' if run['status']=='running' and not args.max_seconds else run['status'],
               finished_at=utc_now(),events=events,received_seconds=received/16000,
               peak_gpu_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None,
               events_sha256=sha256(args.output/'events.jsonl'))
    if args.max_seconds and run['status']=='running': run['status']='partial_smoke'
    if getattr(args,'save_emissions',False):
        frame_ends=np.cumsum([len(row[2]) for row in observations],dtype=np.int64)
        np.savez_compressed(args.output/'emissions.npz',
            log_probs=np.concatenate([row[0] for row in observations]) if observations else np.empty((0,29),dtype=np.float32),
            voice=np.concatenate([row[1] for row in observations]) if observations else np.empty(0,dtype=np.float32),
            times=np.concatenate([row[2] for row in observations]) if observations else np.empty(0,dtype=np.float64),
            packet_frame_ends=frame_ends)
        run['emissions_sha256']=sha256(args.output/'emissions.npz')
        run['emissions_meaning']='exact received acoustic observations only, no references; optional tracker diagnosis/replay'
    atomic_json(args.output/'run.json',run)
    print(json.dumps({key:run[key] for key in ('status','events','received_seconds','readiness_seconds','peak_gpu_bytes')}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audio',type=Path,required=True)
    parser.add_argument('--lyrics',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--right-context',type=float,help='Release delay for CNN/GRU: default0incremental,.24windowed. Emformer fixed.04right blocks.')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--max-seconds',type=float)
    parser.add_argument('--save-emissions',action='store_true',help='Save received acoustic observations for separate tracker ablations; no references')
    parser.add_argument('--deadline',type=float,required=True)
    args=parser.parse_args()
    if args.device=='cuda':
        with process_lock(ROOT/'experiments/streaming-alignment/results/gpu.lock'):replay(args)
    else:replay(args)
