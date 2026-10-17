"""Explicit experimental CPU helper using the existing authenticated transport.

No completed-recording alignment/cache is produced. All PCM stays local, in the
ignored state directory. Underfit checkpoints provide plumbing evidence only.
"""
import argparse
import json
from pathlib import Path
import secrets
import shutil
import sys
import threading
from time import time,perf_counter
import torch
from data import HERE,ROOT,atomic_json,sha256
from recovery import process_lock,utc_now
from stream_session import StreamSession
sys.path.insert(0,str(ROOT))
from local_sync.core import identity
from local_sync.server import make_server


class Capture:
    def __init__(self,manager,track,lines):
        self.id=secrets.token_urlsafe(18);self.track=dict(track);self.directory=manager.state/'jobs'/self.id
        self.directory.mkdir(parents=True,exist_ok=False)
        self.session=StreamSession(manager.model,lines,track['key'],stream_factory=manager.stream_factory,tracker_factory=manager.tracker_factory)
        self.manager=manager;self.status='recording';self.reason=None
        atomic_json(self.directory/'session.json',{'track':track,'lines':lines,'mode':manager.mode,
                    'checkpoint_sha256':manager.checkpoint_hash,'created_at':utc_now()})
        if getattr(self.session.tracker,'provenance',None):
            atomic_json(self.directory/'tracker-provenance.json',self.session.tracker.provenance)

    def summary(self):
        value=self.session.summary()
        value.update(id=self.id,status=self.status,reason=self.reason,mode=self.manager.mode,
                     duration_seconds=self.track['duration'],model_profile='Experimental custom streaming model',
                     prediction_ttl_seconds=max(0.,min(.48,self.session.expires-perf_counter())))
        return value

    def fail(self,reason):
        if self.status=='recording':
            self.session.control('stop',max(0.,min(self.track['duration'],self.session.tracker.endpoint)))
            self.status='plain';self.reason=reason
            atomic_json(self.directory/'finished.json',{'reason':reason,'at':utc_now(),
                        'received_seconds':self.session.accepted_samples/16000})
        return self.summary()

    def accept(self,pcm,sequence,position,paused):
        if self.status!='recording':return self.summary()
        if time()>=self.manager.deadline or shutil.disk_usage(self.directory).free<5*1024**3:
            return self.fail('Local sync stopped at its work or storage limit.')
        if position>self.track['duration']+.5:raise ValueError('Packet exceeds track duration')
        try:self.session.accept(pcm,sequence,position,paused=paused)
        except Exception:
            self.fail('Audio could not be processed. Plain lyrics remain available.');raise
        # Store only after successful validation/inference, never use this file
        # as inference input or silently turn it into a completed timestamp cache.
        if not paused:
            with (self.directory/'audio.pcm').open('ab') as handle:handle.write(pcm)
        value=self.summary()
        with (self.directory/'events.jsonl').open('a',encoding='utf-8') as handle:
            handle.write(json.dumps({'at':utc_now(),'sequence':sequence,'position':position,
                        'packet_bytes':len(pcm),'paused':paused,'response':value},allow_nan=False)+'\n')
        return value


class StreamingManager:
    mode='first-listen experimental';protocol=2;capture_enabled=True

    def __init__(self,state,model,checkpoint_hash,deadline,stream_factory=None,tracker_factory=None):
        self.state=state;self.state.mkdir(parents=True,exist_ok=True)
        self.model=model.eval();self.checkpoint_hash=checkpoint_hash;self.deadline=deadline
        self.stream_factory=stream_factory;self.tracker_factory=tracker_factory;self.lock=threading.RLock();self.sessions={}

    def lookup(self,track,lines):
        identity(track,lines)
        return {'status':'plain','track_key':track['key'],'mode':self.mode,'timings':None}

    def create(self,track,lines):
        identity(track,lines)
        if time()>=self.deadline:raise ValueError('Work-period deadline reached')
        with self.lock:
            for session in self.sessions.values():session.fail('Capture replaced by another track or session.')
            # Files/evidence persist; obsolete IDs cannot receive more audio.
            self.sessions.clear()
            session=Capture(self,track,lines);self.sessions[session.id]=session
            return session.summary()

    def get(self,sid):
        if sid not in self.sessions:raise ValueError('Obsolete session; select the current track again')
        return self.sessions[sid]

    def finish(self,sid):return self.get(sid).fail('First-listen capture finished. No timestamp cache was generated.')


def load_checkpoint(checkpoint,state):
    temporary=state/('checkpoint-'+secrets.token_hex(8)+'.tmp')
    shutil.copyfile(checkpoint,temporary)
    checkpoint_hash=sha256(temporary);snapshot=state/('checkpoint-'+checkpoint_hash[:16]+'.pt')
    if snapshot.exists():
        if sha256(snapshot)!=checkpoint_hash:raise ValueError('Checkpoint snapshot changed')
        temporary.unlink()  # Identical redundant copy created by this call only.
    else:temporary.replace(snapshot)
    record=torch.load(snapshot,map_location='cpu',weights_only=False,mmap=True)  # Own locally trained checkpoint only.
    architecture=record['contract']['architecture']
    for name in ('model.py','incremental_model.py','mel_model.py'):
        expected=record['contract'].get('sources',{}).get(name)
        if expected and sha256(HERE/name)!=expected:raise ValueError('Model source differs from training contract')
    if architecture=='mel':
        from mel_model import MelAcoustic
        model=MelAcoustic();factory=None
    elif architecture=='incremental':
        from incremental_model import IncrementalAcoustic
        model=IncrementalAcoustic();factory=None
    elif architecture=='emformer':
        from emformer_model import EmformerAcoustic,EmformerStream
        model=EmformerAcoustic();factory=EmformerStream
    elif architecture=='mel_phone_frame_ce':
        from phone_model import PhoneAcoustic,PhoneStream
        if record['contract'].get('output0_semantics')!='annotated_silence_NOT_CTC_blank':raise ValueError('Phone checkpoint semantics differ')
        for name in ('phone_model.py','nus48e.py'):
            if record['contract']['sources'][name]!=sha256(HERE/name):raise ValueError('Phone source differs from training contract')
        model=PhoneAcoustic();factory=PhoneStream
    elif architecture=='emformer_dense_phone':
        from emformer_phone import EmformerPhoneAcoustic,EmformerPhoneStream
        contract=record['contract']
        if (contract.get('output0_semantics')!='human_silence_NOT_CTC_blank'
                or contract.get('native_frame_seconds')!=.04):raise ValueError('Native phone checkpoint semantics differ')
        for name in ('emformer_phone.py','emformer_model.py','nus48e.py','phone_alignment.py'):
            if contract['sources'][name]!=sha256(HERE/name):raise ValueError('Native phone source differs from training contract')
        if contract['asset_receipt_sha256']!=sha256(HERE/'.models/emformer-v1/receipt.json'):raise ValueError('Native phone assets changed')
        model=EmformerPhoneAcoustic(initialization='scratch');factory=EmformerPhoneStream
    else:raise ValueError('Expected an incremental model checkpoint')
    model.load_state_dict(record['model']);model.training_contract=record['contract']
    return model.eval(),factory,checkpoint_hash,record['step']


def load_phone_tracker_factory(path,state,contract,dictionary=None):
    from phone_alignment import PhoneTracker,pronounce
    temporary=state/('phone-statistics-'+secrets.token_hex(8)+'.tmp');shutil.copyfile(path,temporary)
    digest=sha256(temporary);snapshot=state/('phone-statistics-'+digest[:16]+'.json')
    if snapshot.exists():
        if sha256(snapshot)!=digest:raise ValueError('Statistics snapshot changed')
        temporary.unlink()
    else:temporary.replace(snapshot)
    statistics=json.loads(snapshot.read_text())
    if (statistics['prepared_manifest_sha256']!=contract['prepared_manifest_sha256']
            or statistics['audit_sha256']!=contract['activity_audit_sha256']
            or statistics['class_counts']!=contract['class_counts'] or statistics['class_weights']!=contract['class_weights']):
        raise ValueError('Phone statistics differ from acoustic training data')
    source_digest=digest;frame_seconds=.02;conversion_source=None
    if contract['architecture']=='emformer_dense_phone':
        from replay_emformer_phone import native_statistics
        statistics=native_statistics(statistics,contract);frame_seconds=.04
        native_path=state/('phone-native40-statistics-'+source_digest[:16]+'.json')
        if native_path.exists():
            if json.loads(native_path.read_text())!=statistics:raise ValueError('Native statistics snapshot changed')
        else:atomic_json(native_path,statistics)
        digest=sha256(native_path);conversion_source=sha256(HERE/'replay_emformer_phone.py')
    PhoneTracker([1],[0],1,statistics)  # Validate dwell/prior/vocabulary before capture.
    def factory(lines):
        tokens,line_ids,receipt=pronounce(lines,dictionary)
        tracker=PhoneTracker(tokens,line_ids,len(lines),statistics)
        tracker.provenance={**receipt,'statistics_sha256':digest,'tracker_source_sha256':sha256(HERE/'phone_alignment.py'),
            'source_statistics_sha256':source_digest,'native_frame_seconds':frame_seconds,'conversion_source_sha256':conversion_source,
            'semantics':'human dense phone/silence HMM; no CTC blank or timing references'}
        return tracker
    return factory


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--state',type=Path,required=True)
    parser.add_argument('--phone-statistics',type=Path,help='Required training-only dwell/prior receipt for dense-phone checkpoints')
    parser.add_argument('--port',type=int,default=43128)
    parser.add_argument('--deadline',type=float,required=True)
    args=parser.parse_args()
    if time()>=args.deadline:parser.error('Work-period deadline reached')
    args.state.mkdir(parents=True,exist_ok=True)
    with process_lock(args.state/'helper.lock'):
        torch.set_num_threads(4)
        model,factory,checkpoint_hash,step=load_checkpoint(args.checkpoint,args.state)
        phone=model.training_contract['architecture'] in ('mel_phone_frame_ce','emformer_dense_phone')
        if phone!=(args.phone_statistics is not None):parser.error('Dense-phone checkpoints require --phone-statistics; other models do not use it')
        tracker_factory=load_phone_tracker_factory(args.phone_statistics,args.state,model.training_contract) if phone else None
        key=args.state/'helper-key.txt'
        if not key.exists():key.write_text(secrets.token_urlsafe(32))
        token=key.read_text().strip()
        if len(token)<32:raise ValueError('Invalid local helper key')
        manager=StreamingManager(args.state,model,checkpoint_hash,args.deadline,factory,tracker_factory)
        server=make_server(manager,token,args.port);server.timeout=.25
        atomic_json(args.state/('helper-start-'+secrets.token_hex(6)+'.json'),{'mode':manager.mode,'checkpoint_sha256':checkpoint_hash,
                    'checkpoint_step':step,'started_at':utc_now(),'deadline':args.deadline})
        print(f'Experimental streaming helper: http://127.0.0.1:{server.server_port}; step{step}; key file:{key.resolve()}',flush=True)
        try:
            while time()<args.deadline:server.handle_request()
        except KeyboardInterrupt:pass
        finally:
            with manager.lock:
                for session in manager.sessions.values():session.fail('Local helper stopped.')
            server.server_close()
