"""Received-only dense-phone replay for both full streaming-encoder arms.

Uses native40ms frames, real right context and cached attention state. No final
padding. This harness accepts no references or stems; score frozen logs later.
"""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
from time import perf_counter,time
import wave
import numpy as np
import torch
from data import HERE,ROOT,atomic_json,sha256
from model import PACKET
from phone_alignment import PhoneTracker,Config,pronounce
from emformer_phone import EmformerPhoneAcoustic,EmformerPhoneStream
from recovery import append_event,process_lock,utc_now


def materialize_checkpoint(origin,target,mode='copy'):
    if target.exists():raise FileExistsError('Preserve existing replay checkpoint')
    if mode=='copy':
        shutil.copyfile(origin,target);return {'mode':'copy'}
    if mode!='hardlink':raise ValueError('Unknown checkpoint materialization')
    receipt_path=origin.with_suffix('.json')
    if not receipt_path.exists():raise ValueError('Hardlink requires a frozen inference export receipt')
    receipt=json.loads(receipt_path.read_text());digest=sha256(origin)
    if (receipt.get('output_sha256')!=digest or receipt.get('output_bytes')!=origin.stat().st_size
            or receipt.get('operation')!='inference-only export, unchanged model tensors and full training contract; source resumable state retained'):
        raise ValueError('Hardlink export receipt/source differs')
    os.link(origin,target)
    return {'mode':'hardlink','export_receipt_sha256':sha256(receipt_path),'frozen_export_sha256':digest,
        'meaning':'same immutable inference-export file, no repeated255MB copy; resumable training source separate and retained'}


def native_statistics(original,contract):
    for key,other in (('prepared_manifest_sha256','prepared_manifest_sha256'),('audit_sha256','activity_audit_sha256'),
                      ('class_counts','class_counts'),('class_weights','class_weights')):
        if original[key]!=contract[other]:raise ValueError('Statistics differ from human training source')
    if tuple(original['classes'])!=tuple(contract['labels']):raise ValueError('Phone vocabularies differ')
    means=np.asarray(original['mean_phone_duration_seconds'],dtype=np.float64)
    if means.shape!=(40,) or not np.isfinite(means).all() or np.any(means<=0):raise ValueError('Invalid training durations')
    return {**original,'stay_probabilities':np.clip(1-.04/np.maximum(.04,means),.5,.995).tolist(),
        'runtime_frame_seconds':.04,'duration_policy':'same geometric train-duration policy at native40ms; no dev/test fitting',
        'prior_policy':original['prior_policy']+'; original20ms training counts shared between encoder arms',
        'tracker_grid_limit':'unchanged minimum50history frames requires2s at40ms, versus1s at20ms; both encoder arms identical'}


def replay(args,dictionary=None):
    if time()>=args.deadline:raise TimeoutError('Work-period deadline')
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    args.output.mkdir(parents=True,exist_ok=False);source=args.output/'source';source.mkdir()
    names=('replay_emformer_phone.py','emformer_phone.py','emformer_model.py','phone_alignment.py','nus48e.py','model.py','data.py')
    for name in names:shutil.copyfile(HERE/name,source/name)
    started=perf_counter();checkpoint=args.output/'checkpoint.pt'
    materialization=materialize_checkpoint(args.checkpoint,checkpoint,getattr(args,'checkpoint_materialization','copy'))
    state=torch.load(checkpoint,map_location='cpu',weights_only=False);contract=state['contract']
    if materialization['mode']=='hardlink' and ('optimizer' in state or not state.get('source_checkpoint_sha256')):
        raise ValueError('Hardlink only frozen inference-only exports, never mutable training checkpoints')
    if (contract['architecture']!='emformer_dense_phone' or contract['native_frame_seconds']!=.04
            or contract['output0_semantics']!='human_silence_NOT_CTC_blank'):raise ValueError('Expected native dense-phone encoder checkpoint')
    for name in ('emformer_phone.py','emformer_model.py','nus48e.py','phone_alignment.py','model.py','data.py'):
        if contract['sources'][name]!=sha256(HERE/name):raise ValueError('Model/runtime source changed: '+name)
    if contract['asset_receipt_sha256']!=sha256(HERE/'.models/emformer-v1/receipt.json'):raise ValueError('Cached asset receipt changed')
    shutil.copyfile(args.statistics,args.output/'source-statistics.json')
    statistics=native_statistics(json.loads((args.output/'source-statistics.json').read_text()),contract)
    atomic_json(args.output/'statistics.json',statistics)
    lyrics=[line.strip() for line in args.lyrics.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    tokens,line_ids,pronunciation=pronounce(lyrics,dictionary);atomic_json(args.output/'pronunciations.json',pronunciation)
    config=Config();tracker=PhoneTracker(tokens,line_ids,len(lyrics),statistics,config)
    # Loading our entire saved model overrides fresh construction. Never choose
    # pretraining here based on an arm's label or accidentally mix head weights.
    model=EmformerPhoneAcoustic(initialization='scratch').to(args.device).eval();model.load_state_dict(state['model'],strict=True)
    stream=EmformerPhoneStream(model,args.device);step=state['step'];del state
    if args.device=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    readiness=perf_counter()-started
    with wave.open(str(args.audio)) as handle:
        if (handle.getframerate(),handle.getnchannels(),handle.getsampwidth())!=(16000,1,2):raise ValueError('Expected16kmonoPCM16')
        duration=handle.getnframes()/16000
    run={'schema':1,'status':'running','started_at':utc_now(),'mode':'received native dense-phone full-encoder replay; not live browser',
        'architecture':'emformer_dense_phone','checkpoint_source':str(args.checkpoint.resolve()),'checkpoint_sha256':sha256(checkpoint),
        'checkpoint_materialization':materialization,
        'checkpoint_step':step,'training_contract':contract,'device':args.device,
        'audio':str(args.audio.resolve()),'audio_sha256':sha256(args.audio),'audio_info':{'duration_seconds':duration},
        'lyrics':str(args.lyrics.resolve()),'lyrics_sha256':sha256(args.lyrics),'readiness_seconds':readiness,
        'statistics_sha256':sha256(args.output/'statistics.json'),'source_statistics_sha256':sha256(args.output/'source-statistics.json'),
        'pronunciation_sha256':sha256(args.output/'pronunciations.json'),'tracker_config':asdict(config),
        'source_sha256':{name:sha256(source/name) for name in names},
        'block_context':{'main_seconds':.16,'right_seconds':.04,'spectral_right_seconds':.0125,'native_frame_seconds':.04},
        'final_partial_packet_policy':'receive all PCM; no padding or flushing incomplete encoder blocks; trailing abstention remains scored',
        'semantics':'dense human silence0, train-duration geometric HMM at native40ms; undo CE weights and original train priors',
        'limitations':'no reference/stems/future audio; no browser/capture/transport overhead; conditional graph mass is not calibrated correctness'}
    atomic_json(args.output/'run.json',run);(args.output/'events.jsonl').touch()
    previous=readiness;received=sequence=0;observations=[];limit=round(args.max_seconds*16000) if args.max_seconds else None
    with wave.open(str(args.audio)) as handle:
        while limit is None or received<limit:
            if time()>=args.deadline:run['status']='deadline_stopped';break
            begin=perf_counter();raw=handle.readframes(min(PACKET,limit-received) if limit else PACKET)
            if not raw:break
            received+=len(raw)//2;endpoint=received/16000;packet=np.frombuffer(raw,dtype='<i2').astype(np.float32)/32768
            preprocessing=perf_counter()-begin;begin=perf_counter();log_probs,voice,times=stream.accept(packet)
            if args.device=='cuda':torch.cuda.synchronize()
            acoustic=perf_counter()-begin;begin=perf_counter()
            prediction=tracker.accept(log_probs.numpy(),voice.numpy(),times.numpy(),endpoint);tracking=perf_counter()-begin
            service=preprocessing+acoustic+tracking;available_start=max(endpoint,previous)
            event={'sequence':sequence,'prefix_end':endpoint,'window_start':0.,'window_end':endpoint,
                'inference_start':available_start,'inference_seconds':acoustic,'preprocess_seconds':preprocessing,
                'tracking_seconds':tracking,'service_seconds':service,'queue_seconds':available_start-endpoint,
                'available_at':available_start+service,'latest_acoustic_time':float(times[-1]) if len(times) else None,**prediction}
            append_event(args.output/'events.jsonl',event);previous=event['available_at'];sequence+=1
            if args.save_emissions:observations.append((log_probs.numpy(),voice.numpy(),times.numpy()))
    if materialization['mode']=='hardlink' and sha256(checkpoint)!=materialization['frozen_export_sha256']:
        raise ValueError('Immutable inference export changed during replay')
    run.update(status=('partial_smoke' if args.max_seconds and received/16000<duration else 'complete') if run['status']=='running' else run['status'],
        finished_at=utc_now(),received_seconds=received/16000,events=sequence,events_sha256=sha256(args.output/'events.jsonl'),
        peak_gpu_bytes=torch.cuda.max_memory_allocated() if args.device=='cuda' else None)
    if args.save_emissions:
        np.savez_compressed(args.output/'emissions.npz',log_probs=np.concatenate([r[0] for r in observations]) if observations else np.empty((0,40),dtype=np.float32),
            voice=np.concatenate([r[1] for r in observations]) if observations else np.empty(0,dtype=np.float32),
            times=np.concatenate([r[2] for r in observations]) if observations else np.empty(0,dtype=np.float64),
            packet_frame_ends=np.cumsum([len(r[2]) for r in observations],dtype=np.int64))
        run['emissions_sha256']=sha256(args.output/'emissions.npz')
    atomic_json(args.output/'run.json',run)
    print(json.dumps({key:run[key] for key in ('status','events','checkpoint_step','received_seconds','readiness_seconds')}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('audio','lyrics','checkpoint','statistics','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu');parser.add_argument('--save-emissions',action='store_true')
    parser.add_argument('--checkpoint-materialization',choices=('copy','hardlink'),default='copy',help='Hardlink only frozen receipt-verified inference exports on the same filesystem')
    parser.add_argument('--max-seconds',type=float);parser.add_argument('--deadline',type=float,required=True);args=parser.parse_args()
    if args.max_seconds is not None and (not np.isfinite(args.max_seconds) or args.max_seconds<=0):parser.error('Invalid replay limit')
    if args.device=='cuda':
        with process_lock(ROOT/'experiments/streaming-alignment/results/gpu.lock'):replay(args)
    else:replay(args)
