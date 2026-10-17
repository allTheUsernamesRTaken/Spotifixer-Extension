"""Received phone replay with explicit dense-silence versus trained-CTC semantics.

Cached state and optional exact received emissions; startup/service/queue included.
This is packet replay, not live Spotify or a completed-recording timestamp cache.
Default: dense human silence/HMM. --sequence-output: actual separate learned
CTC blank and standard repeated-phone topology; never relabel dense silence.
--event-output: directly supervised phone-onset events with a no-onset self-loop;
identical adjacent phone events remain distinct, without CTC repeat collapse.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
from time import perf_counter,time
import wave
import numpy as np
import torch
from data import HERE,ROOT,atomic_json,sha256
from model import PACKET
from phone_alignment import PhoneTracker,Config,pronounce
from phone_model import PhoneAcoustic,PhoneStream
from recovery import append_event,process_lock,utc_now


def replay(args,dictionary=None):
    if time()>=args.deadline:raise TimeoutError('Work-period deadline')
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    args.output.mkdir(parents=True,exist_ok=False);source=args.output/'source';source.mkdir()
    sequence_output=getattr(args,'sequence_output',False)
    event_output=getattr(args,'event_output',False)
    onset_hmm=getattr(args,'onset_hmm',None)
    if sum((bool(sequence_output),bool(event_output),bool(onset_hmm)))>1:raise ValueError('Choose one explicit CTC/onset replay mode')
    if onset_hmm not in (None,'learned','fixed'):raise ValueError('Unknown onset-HMM comparison mode')
    uses_onset=event_output or onset_hmm is not None
    end_blank_line=getattr(args,'ctc_end_blank_line','gap')
    if not sequence_output and end_blank_line!='gap':raise ValueError('CTC display policy requires actual sequence output')
    names=('replay_phone.py','phone_alignment.py','phone_model.py','nus48e.py','mel_model.py','incremental_model.py','model.py')
    if sequence_output:names+=('phone_ctc_runtime.py','phone_sequence.py')
    if uses_onset:names+=('phone_onset_model.py','phone_event_runtime.py')
    if onset_hmm:names+=('phone_onset_hmm.py',)
    for name in names:shutil.copyfile(HERE/name,source/name)
    start=perf_counter();checkpoint=args.output/'checkpoint.pt';shutil.copyfile(args.checkpoint,checkpoint)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False);contract=state['contract']
    if uses_onset:
        if (contract['architecture']!='mel_phone_frame_onset_events'
                or contract['event_output0']!='no_new_phone_onset_NOT_silence_NOT_CTC_repeat_blank'):
            raise ValueError('Expected actual directly supervised onset-event head')
        base=contract['parent_contract']
        if contract['sources']['phone_onset_model.py']!=sha256(HERE/'phone_onset_model.py'):raise ValueError('Onset acoustic source changed')
    elif sequence_output:
        if (contract['architecture'] not in ('mel_phone_frame_ce_sequence','mel_phone_frame_ce_independent_sequence')
                or contract['sequence_output0']!='separate_learned_CTC_blank'):raise ValueError('Expected actual separately trained CTC head')
        base=contract['parent_contract']
        if contract['sources']['phone_sequence.py']!=sha256(HERE/'phone_sequence.py'):raise ValueError('Sequence source changed')
        if contract['architecture']=='mel_phone_frame_ce_independent_sequence':
            name='phone_separate_sequence.py'
            if contract['sources'][name]!=sha256(HERE/name):raise ValueError('Independent sequence source changed')
            names+=(name,);shutil.copyfile(HERE/name,source/name)
    else:
        if contract['architecture']!='mel_phone_frame_ce' or contract['output0_semantics']!='annotated_silence_NOT_CTC_blank':
            raise ValueError('Expected own dense phone model; sequence/event outputs need an explicit mode')
        base=contract
    for name in ('phone_model.py','nus48e.py','mel_model.py','incremental_model.py','model.py'):
        if contract['sources'][name]!=sha256(HERE/name):raise ValueError('Acoustic source contract changed')
    shutil.copyfile(args.statistics,args.output/'statistics.json');statistics=json.loads((args.output/'statistics.json').read_text())
    if (statistics['prepared_manifest_sha256']!=base['prepared_manifest_sha256']
            or statistics['audit_sha256']!=base['activity_audit_sha256']
            or statistics['class_counts']!=base['class_counts']
            or statistics['class_weights']!=base['class_weights']):raise ValueError('Statistics differ from model training-only source')
    lyrics=[line.strip() for line in args.lyrics.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    tokens,line_ids,pronunciation=pronounce(lyrics,dictionary)
    atomic_json(args.output/'pronunciations.json',pronunciation)
    if onset_hmm:
        from phone_onset_model import PhoneOnsetEventAcoustic
        from phone_onset_hmm import OnsetHmmStream,OnsetPhoneTracker
        config=Config()
        tracker=(OnsetPhoneTracker if onset_hmm=='learned' else PhoneTracker)(tokens,line_ids,len(lyrics),statistics,config)
        model=PhoneOnsetEventAcoustic(base['class_weights'],contract['onset_statistics']['positive_weight']).to(args.device).eval()
        stream=OnsetHmmStream(model,args.device)
    elif event_output:
        from phone_onset_model import PhoneOnsetEventAcoustic
        from phone_event_runtime import PhoneEventTracker,PhoneEventStream
        config=Config(prior_power=0.);tracker=PhoneEventTracker(tokens,line_ids,len(lyrics),config,base['class_weights'])
        model=PhoneOnsetEventAcoustic(base['class_weights'],contract['onset_statistics']['positive_weight']).to(args.device).eval()
        stream=PhoneEventStream(model,args.device)
    elif sequence_output:
        from phone_ctc_runtime import PhoneCtcTracker,PhoneCtcAcoustic,PhoneCtcStream
        config=Config(prior_power=0.);tracker=PhoneCtcTracker(tokens,line_ids,len(lyrics),config,end_blank_line)
        if contract['architecture']=='mel_phone_frame_ce_independent_sequence':
            from phone_separate_sequence import SeparatePhoneCtcAcoustic
            model=SeparatePhoneCtcAcoustic().to(args.device).eval()
        else:model=PhoneCtcAcoustic().to(args.device).eval()
        stream=PhoneCtcStream(model,args.device)
    else:
        config=Config();tracker=PhoneTracker(tokens,line_ids,len(lyrics),statistics,config)
        model=PhoneAcoustic().to(args.device).eval();stream=PhoneStream(model,args.device)
    model.load_state_dict(state['model'],strict=True)
    if args.device=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    readiness=perf_counter()-start
    with wave.open(str(args.audio)) as handle:
        if (handle.getframerate(),handle.getnchannels(),handle.getsampwidth())!=(16000,1,2):raise ValueError('Expected normalized mono16kPCM16')
        duration=handle.getnframes()/16000
    run={'schema':1,'status':'running','started_at':utc_now(),'mode':'received-packet dense human-phone HMM replay; not live browser',
        'architecture':'mel_phone_frame_ce','checkpoint_source':str(args.checkpoint.resolve()),'checkpoint_sha256':sha256(checkpoint),
        'checkpoint_step':state['step'],'training_contract':contract,'device':args.device,
        'audio':str(args.audio.resolve()),'audio_sha256':sha256(args.audio),'audio_info':{'duration_seconds':duration},
        'lyrics':str(args.lyrics.resolve()),'lyrics_sha256':sha256(args.lyrics),'readiness_seconds':readiness,
        'statistics_sha256':sha256(args.output/'statistics.json'),'pronunciation_sha256':sha256(args.output/'pronunciations.json'),
        'source_sha256':{name:sha256(source/name) for name in names},'tracker_config':asdict(config),
        'semantics':'dense silence0, optional silence states, geometric training-only phone dwell; undo CE class weights and train priors',
        'limitations':'no reference/audio stems/future samples accepted; no browser/capture/transport overhead; conditional graph mass is not correctness calibration'}
    atomic_json(args.output/'run.json',run);(args.output/'events.jsonl').touch()
    if sequence_output:
        run.update(architecture='mel_phone_sequence_ctc',mode='received actual phone-CTC head replay; not live browser',
            semantics='sequence0real learned CTC blank, adjacent repeats require blank; internal blanks retain line; dense silence output never consumed; identity emissions, no CE/prior/dwell correction',
            ctc_end_blank_line=end_blank_line,
            statistics_role='original human training-source provenance only; no dwell/class-weight/prior correction applied')
        atomic_json(args.output/'run.json',run)
    if event_output:
        run.update(architecture='mel_phone_onset_events',mode='received directly timed phone-onset events; not live browser',
            semantics='event0no new phone onset, not silence or CTC repeat blank; one phone advance per event frame, repeats do not collapse; same-frame dense posterior confirms ongoing phone under unchanged voice/phone thresholds',
            statistics_role='original dense training-source provenance; event probabilities use contract training class/positive weights, no HMM dwell/prior correction')
        atomic_json(args.output/'run.json',run)
    if onset_hmm:
        run.update(architecture='mel_phone_onset_hmm_'+onset_hmm,mode='received dense acoustic HMM, '+onset_hmm+' onset transition control; not live browser',
            onset_hmm_mode=onset_hmm,
            semantics='dense0human silence; received onset/voice probabilities guide phone advancement/gap transitions in learned mode; fixed mode keeps original train-duration HMM; both compute identical acoustic/onset heads',
            statistics_role='same original dense CE weights and train frame priors; geometric dwell only used by fixed control, learned transitions normalized per received frame')
        atomic_json(args.output/'run.json',run)
    previous=readiness;received=0;sequence=0;observations=[];limit=round(args.max_seconds*16000) if args.max_seconds else None
    with wave.open(str(args.audio)) as handle:
        while limit is None or received<limit:
            if time()>=args.deadline:run['status']='deadline_stopped';break
            begin=perf_counter();raw=handle.readframes(min(PACKET,limit-received) if limit else PACKET)
            if not raw:break
            received+=len(raw)//2;endpoint=received/16000;packet=np.frombuffer(raw,dtype='<i2').astype(np.float32)/32768
            preprocessing=perf_counter()-begin;begin=perf_counter();log_probs,voice,times=stream.accept(packet)
            if args.device=='cuda':torch.cuda.synchronize()
            acoustic=perf_counter()-begin;begin=perf_counter()
            if onset_hmm=='learned':prediction=tracker.accept(log_probs.numpy(),voice.numpy(),times.numpy(),endpoint,stream.last_onset_probability.numpy())
            elif event_output:prediction=tracker.accept(log_probs.numpy(),voice.numpy(),times.numpy(),endpoint,stream.last_dense_log_probs.numpy())
            else:prediction=tracker.accept(log_probs.numpy(),voice.numpy(),times.numpy(),endpoint)
            tracking=perf_counter()-begin
            service=preprocessing+acoustic+tracking;available_start=max(endpoint,previous)
            event={'sequence':sequence,'prefix_end':endpoint,'window_start':0.,'window_end':endpoint,
                'inference_start':available_start,'inference_seconds':acoustic,'preprocess_seconds':preprocessing,
                'tracking_seconds':tracking,'service_seconds':service,'queue_seconds':available_start-endpoint,
                'available_at':available_start+service,'latest_acoustic_time':float(times[-1]) if len(times) else None,**prediction}
            append_event(args.output/'events.jsonl',event);previous=event['available_at'];sequence+=1
            if args.save_emissions:
                observation=(log_probs.numpy(),voice.numpy(),times.numpy())
                if event_output:observation+=(stream.last_dense_log_probs.numpy(),)
                elif onset_hmm:observation+=(stream.last_onset_probability.numpy(),)
                observations.append(observation)
    run.update(status=('partial_smoke' if args.max_seconds and received/16000<duration else 'complete') if run['status']=='running' else run['status'],
        finished_at=utc_now(),received_seconds=received/16000,events=sequence,events_sha256=sha256(args.output/'events.jsonl'),
        peak_gpu_bytes=torch.cuda.max_memory_allocated() if args.device=='cuda' else None)
    if args.save_emissions:
        additional={'dense_log_probs':np.concatenate([row[3] for row in observations]) if observations else np.empty((0,40),dtype=np.float32)} if event_output else {}
        if onset_hmm:additional={'onset_probability':np.concatenate([row[3] for row in observations]) if observations else np.empty(0,dtype=np.float32)}
        np.savez_compressed(args.output/'emissions.npz',log_probs=np.concatenate([r[0] for r in observations]) if observations else np.empty((0,40),dtype=np.float32),
            voice=np.concatenate([r[1] for r in observations]) if observations else np.empty(0,dtype=np.float32),
            times=np.concatenate([r[2] for r in observations]) if observations else np.empty(0,dtype=np.float64),
            packet_frame_ends=np.cumsum([len(r[2]) for r in observations],dtype=np.int64),**additional)
        run['emissions_sha256']=sha256(args.output/'emissions.npz')
    atomic_json(args.output/'run.json',run)
    print(json.dumps({k:run[k] for k in ('status','events','checkpoint_step','received_seconds','readiness_seconds')}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('audio','lyrics','checkpoint','statistics','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu');parser.add_argument('--save-emissions',action='store_true')
    parser.add_argument('--sequence-output',action='store_true',help='Actual separately learned CTC blank/phone head, never dense silence-as-blank')
    parser.add_argument('--event-output',action='store_true',help='Directly timed phone-onset head; no-onset is neither dense silence nor CTC repeat blank')
    parser.add_argument('--onset-hmm',choices=('learned','fixed'),help='Same acoustic/onset heads: learned normalized transitions or original fixed-duration control')
    parser.add_argument('--ctc-end-blank-line',choices=('gap','previous_line'),default='gap',
        help='Original gap baseline or retain previous line through trailing blanks under unchanged voice/phone gates')
    parser.add_argument('--max-seconds',type=float);parser.add_argument('--deadline',type=float,required=True);args=parser.parse_args()
    if args.max_seconds is not None and (not np.isfinite(args.max_seconds) or args.max_seconds<=0):parser.error('Invalid replay limit')
    if args.device=='cuda':
        with process_lock(ROOT/'experiments/streaming-alignment/results/gpu.lock'):replay(args)
    else:replay(args)
