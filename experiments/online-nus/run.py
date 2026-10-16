"""Packet-only NUS online replay. Annotation loading is confined to evaluation.

The model process never receives a WAV path or annotation timestamps. Optional
--known-duration explicitly supplies WAV-header duration as a proxy for metadata
already available in the player; ordinary runs do not receive it. All
lyrics are known, as they would be in the extension. Record measured blocking
round-trip service including IPC and compute; replay delivery includes backlog.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from time import perf_counter
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(HERE.parent/'streaming-alignment'))
sys.path.insert(0,str(HERE.parent/'online-ctc'))
from local_sync.convert import model_tokens, VOCABULARY
from acoustic import received_packets
from engine import audio_info
from recovery import atomic_json, append_event, sha256, process_lock, utc_now


def linux(path):
    s=Path(path).resolve().as_posix()
    if s[1:3]!=':/': raise ValueError('Expected a local Windows drive')
    return '/mnt/'+s[0].lower()+s[2:]


def run(args):
    args.output.mkdir(parents=True,exist_ok=False)
    source=args.output/'source';source.mkdir()
    for name in ['stream.cc','recency.h','forward.h','run.py','launch.sh','compile_graph.sh','build.sh','lexicon.py']:
        shutil.copyfile(HERE/name,source/name)
    lines=[s.strip() for s in args.lyrics.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    dictionary={word:int(index) for word,index in (s.rsplit(None,1) for s in VOCABULARY.read_text().splitlines())}
    oov=int((VOCABULARY.parent/'oov.int').read_text())
    word_ids=[];line_for_word=[];words=[]
    for index,line in enumerate(lines):
        group,_=model_tokens(line)
        if not group: raise ValueError('Unsupported empty model line')
        words.extend(group);word_ids.extend(dictionary.get(w,oov) for w in group)
        line_for_word.extend([index]*len(group))
    (args.output/'text.int').write_text('song '+' '.join(map(str,word_ids))+'\n',encoding='ascii')
    meta={'status':'preparing','started_at':utc_now(),'pid':__import__('os').getpid(),
          'mode':'causal received-packet online NUS; no recording path or duration in decoder',
          'audio_info':audio_info(args.audio),'audio_sha256':sha256(args.audio),
          'lyrics':str(args.lyrics.resolve()),'lyrics_sha256':sha256(args.lyrics),'stride':args.stride,
          'frames_per_chunk':args.frames,'beam':args.beam,'endpoint_scores':args.endpoint_scores,'deadline_epoch':args.deadline,'max_seconds':args.max_seconds,
          'binary_sha256':sha256(HERE/'.build'/args.binary),
          'model_override':str(args.model.resolve()) if args.model else None,
          'model_override_sha256':sha256(args.model) if args.model else None,
          'duration_prior':{'consonant_seconds':args.consonant_max,'vowel_seconds':args.vowel_max},
          'score_memory_seconds':args.score_memory,'max_active':args.max_active,
          'commit_lag_words':args.commit_lag_words,'commit_stability_seconds':args.commit_stability,
          'forward_mass':args.forward_mass,
          'original_forward_weights':args.original_forward_weights,
          'partial_word_times':args.partial_word_times,
          'known_duration_metadata':audio_info(args.audio)['duration_seconds'] if args.known_duration else None,
          'known_duration_source':'WAV header proxy for known player metadata' if args.known_duration else None,
          'source_sha256':{p.name:sha256(p) for p in source.iterdir()},'word_ids':word_ids,'words':words,
          'line_for_word':line_for_word}
    atomic_json(args.output/'run.json',meta)
    vocals=None
    if args.causal_vocals:
        from causal_vocals import DemucsVocals
        shutil.copyfile(HERE/'causal_vocals.py',source/'causal_vocals.py')
        vocals=DemucsVocals()
        meta['causal_vocals']=vocals.metadata
        meta['source_sha256']['causal_vocals.py']=sha256(source/'causal_vocals.py')
        atomic_json(args.output/'run.json',meta)
    if args.small_lexicon:
        from lexicon import write_lexicon
        meta['lexicon']=write_lexicon(lines,args.output,args.vowel_repeats)
    with (args.output/'graph.log').open('w') as log:
        tick=perf_counter()
        if args.reuse_graph:
            if (args.reuse_graph/'text.int').read_bytes()!=(args.output/'text.int').read_bytes():
                raise ValueError('Reused graph has different lyrics')
            shutil.copyfile(args.reuse_graph/'graph.ark',args.output/'graph.ark')
            meta['reused_graph']=str(args.reuse_graph.resolve())
        else:
            if args.lexicon_archive:
                from local_sync.lexicon_archive import ArchivedLexicon
                reader=ArchivedLexicon(args.lexicon_archive)
                try: meta['lexicon']=reader.extract(word_ids,args.output/'L.fst',deadline=args.deadline)
                finally: reader.close()
            subprocess.run(['wsl','-d','Ubuntu-24.04','--','timeout','180','bash',linux(HERE/'compile_graph.sh'),linux(ROOT),linux(args.output),linux(args.model) if args.model else ''],
                           stdout=log,stderr=subprocess.STDOUT,check=True)
        meta['graph_seconds']=perf_counter()-tick
        meta['graph_sha256']=sha256(args.output/'graph.ark')
    command=['wsl','-d','Ubuntu-24.04','--','timeout','--signal=TERM','--kill-after=10s',
             str(min(1800,max(1,int(args.deadline-datetime.now(timezone.utc).timestamp())))),
             'bash',linux(HERE/'launch.sh'),linux(ROOT),linux(args.output),str(args.frames),str(args.beam),str(args.endpoint_scores).lower(),args.binary,str(args.consonant_max),str(args.vowel_max),str(args.score_memory),str(args.max_active),str(args.commit_lag_words),str(args.commit_stability),str(args.forward_mass).lower(),str(args.partial_word_times).lower(),str(meta['known_duration_metadata']) if args.known_duration else '0',str(args.original_forward_weights).lower()]
    command.append(linux(args.model) if args.model else '')
    with (args.output/'decoder.log').open('w') as log:
        tick=perf_counter()
        proc=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)
        try:
            ready=json.loads(proc.stdout.readline())
            meta.update(status='running',startup_roundtrip_seconds=perf_counter()-tick,decoder=ready)
            atomic_json(args.output/'run.json',meta)
            replay_started=perf_counter();previous=0.;events=0
            for endpoint,pcm,resample_seconds in received_packets(args.audio,args.stride):
                if datetime.now(timezone.utc).timestamp()>=args.deadline: raise TimeoutError('Work-period deadline')
                tick=perf_counter()
                vocal_tick=perf_counter()
                if vocals:pcm=vocals.push(pcm)
                vocal_seconds=perf_counter()-vocal_tick if vocals else 0.
                data=(pcm*32768).astype('<f4').tobytes()
                proc.stdin.write(struct.pack('<I',len(pcm))+data);proc.stdin.flush()
                observed=json.loads(proc.stdout.readline())
                service=perf_counter()-tick+resample_seconds
                if abs(observed['prefix_end']-endpoint)>.0001: raise ValueError('Received prefix mismatch')
                decoded=observed['words']
                if decoded!=word_ids[:len(decoded)]: raise ValueError('Graph emitted a different lyric prefix')
                index=line_for_word[len(decoded)-1] if decoded else None
                start=max(endpoint,previous);previous=start+service
                event={**observed,'pcm_prefix_end':observed['prefix_end'],'sequence':events,'prefix_end':endpoint,'window_start':0.,'window_end':endpoint,
                       'inference_start':start,'inference_seconds':service,'service_seconds':service,
                       'queue_seconds':start-endpoint,'available_at':previous,'line_index':index,
                       'boundary':None,'revisions':[],'reason':'partial_nus' if index is not None else 'warming',
                       'resample_seconds':resample_seconds,'vocal_seconds':vocal_seconds,
                       'vocal_window_start':max(0.,endpoint-7.) if vocals else None}
                # Keep measured IPC service as the scoring service, not internal compute alone.
                event['decoder_seconds']=observed['service_seconds'];event['service_seconds']=service
                if args.forward_mass:
                    gate_tick=perf_counter()
                    import math
                    masses={}
                    for count,cost in observed.get('endpoint_costs',[]):
                        line=line_for_word[count-1] if count else None
                        masses[line]=masses.get(line,0.)+math.exp(-cost)
                    total_mass=sum(masses.values())
                    best=max(masses,key=masses.get) if masses else None
                    mass=masses.get(best,0.)/total_mass if total_mass else 0.
                    event.update(line_index=best if mass>=.9 and observed['voice_mass']>=.5 else None,
                                 best_line=best,line_mass=mass,reason='forward_mass' if mass>=.9 and observed['voice_mass']>=.5 else 'uncertain_forward_mass')
                    gating=perf_counter()-gate_tick
                    service+=gating;previous+=gating
                    event.update(inference_seconds=service,service_seconds=service,
                                 available_at=previous,tracking_seconds=gating)
                append_event(args.output/'events.jsonl',event)
                events+=1
                if events%100==0:
                    atomic_json(args.output/'progress.json',{'prefix_end':endpoint,'events':events,'queue_seconds':event['queue_seconds']})
                if args.max_seconds and endpoint>=args.max_seconds: break
            flush_tick=perf_counter()
            proc.stdin.write(struct.pack('<I',0));proc.stdin.flush()
            flush=json.loads(proc.stdout.readline())
            flush_service=perf_counter()-flush_tick
            proc.stdin.close();proc.wait(timeout=30)
            if proc.returncode: raise RuntimeError('Decoder failed: '+str(proc.returncode))
            atomic_json(args.output/'flush.json',{**flush,'available_at':max(endpoint,previous)+flush_service,
                        'measured_service_seconds':flush_service,'input_finished':True})
            meta.update(status='partial' if args.max_seconds else 'complete',events=events,processing_seconds=perf_counter()-replay_started)
        except Exception as error:
            meta.update(status='failed',error=f'{type(error).__name__}: {error}')
            raise
        finally:
            if proc.poll() is None:
                proc.kill();proc.wait(timeout=15)
            meta['finished_at']=utc_now()
            if vocals:meta.update(vocals.resources())
            if (args.output/'events.jsonl').exists():meta['events_sha256']=sha256(args.output/'events.jsonl')
            atomic_json(args.output/'run.json',meta)
    if args.reference:
        from evaluate import evaluate_directory
        e=evaluate_directory(args.output,args.reference)
        print(json.dumps({k:e[k] for k in ['correct_line_coverage','accuracy_when_predicting','unacquired_lines','real_time_factor','end_to_end_seconds']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['audio','lyrics','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--reference',type=Path);p.add_argument('--stride',type=float,default=.24)
    p.add_argument('--frames',type=int,default=24);p.add_argument('--deadline',type=float,required=True)
    p.add_argument('--beam',type=float,default=200)
    p.add_argument('--binary',default='stream-v3')
    p.add_argument('--consonant-max',type=float,default=0.)
    p.add_argument('--vowel-max',type=float,default=0.)
    p.add_argument('--score-memory',type=float,default=0.)
    p.add_argument('--max-active',type=int,default=10000)
    p.add_argument('--commit-lag-words',type=int,default=0)
    p.add_argument('--commit-stability',type=float,default=1.5)
    p.add_argument('--endpoint-scores',action='store_true')
    p.add_argument('--forward-mass',action='store_true')
    p.add_argument('--original-forward-weights',action='store_true')
    p.add_argument('--partial-word-times',action='store_true')
    p.add_argument('--known-duration',action='store_true',help='Supply WAV header duration as a declared player-metadata proxy')
    p.add_argument('--max-seconds',type=float)
    p.add_argument('--causal-vocals',action='store_true')
    p.add_argument('--small-lexicon',action='store_true')
    p.add_argument('--reuse-graph',type=Path)
    p.add_argument('--model',type=Path,help='Research-only model override; forces recompilation of its transition graph')
    p.add_argument('--lexicon-archive',type=Path,help='Exact original song pronunciations from the prepared archive')
    p.add_argument('--vowel-repeats',type=int,default=4)
    args=p.parse_args()
    if args.causal_vocals and args.stride != 1:p.error('Frozen causal vocal frontend uses one-second packets')
    if args.model and args.reuse_graph:p.error('Model overrides require a newly compiled matching graph')
    if args.forward_mass and (not args.endpoint_scores or args.score_memory or args.commit_lag_words):
        p.error('Forward mass requires endpoint scores, no discount and no commitment')
    if args.original_forward_weights and not args.forward_mass:p.error('Original weights require forward mass')
    if args.partial_word_times and (args.forward_mass or args.score_memory):
        p.error('Partial word times require the cumulative decoder')
    if args.known_duration and (not args.score_memory or args.commit_lag_words or args.forward_mass):
        p.error('Duration prior requires recency without commitment or forward mass')
    from contextlib import nullcontext
    with process_lock(HERE.parent/'cached-alignment/results/legacy.lock'):
        with process_lock(HERE.parent/'streaming-alignment/results/gpu.lock') if args.causal_vocals else nullcontext():
            run(args)
