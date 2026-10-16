"""Freeze received-PCM English SOFA predictions; no timing-reference input."""
import argparse
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter,time
import numpy as np
import torch
from prepare_muljam import HERE,ROOT,atomic_json,sha256
from sofa_stream import SofaStream
from phone_tracker import Filter,pronounce
from duration_phone import line_log_probabilities
from capture_pcm import render_pcm16
sys.path.insert(0,str(HERE.parent/'online-ctc'))
from acoustic import received_packets
from engine import audio_info
from recovery import append_event,process_lock


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--selection',type=Path)
    parser.add_argument('--reuse-completed',type=Path)
    parser.add_argument('--deadline',type=float,required=True)
    args=parser.parse_args(); args.output=args.output.resolve()
    contexts={'context0':0.,'context240':.24}; jobs=[]
    cohort=HERE/'results/muljam-cohort-v1'
    if args.selection:
        selected=json.loads(args.selection.read_text()); variant=selected['selected']
        if variant not in contexts or selected['plan_sha256']!=sha256(HERE/'sofa-causal-plan-v1.json'):
            raise ValueError('Frozen SOFA validation selection required')
        contexts={variant:contexts[variant]}; mode='selected regression'
        for identity in ('jam01','jam02','fresh03','fresh08','new01'):
            previous=json.loads((HERE/f'results/transition-map-causal-v2/original/{identity}/run.json').read_text())
            lyrics=Path(previous['lyrics']); jobs.append((identity,lyrics.with_name('audio.wav'),lyrics))
    else:
        mode='validation'
        for row in json.loads((cohort/'selection.json').read_text())['songs']:
            if row['split']=='valid': jobs.append((row['id'],cohort/'audio'/row['id']/'audio.wav',cohort/'audio'/row['id']/'lyrics.txt'))
        if len(jobs)!=10: raise ValueError('Exact10validation artists required')
    args.output.mkdir(parents=True,exist_ok=True); source=args.output/'source'; source.mkdir(exist_ok=True)
    originals=[HERE/name for name in ('replay_sofa.py','sofa_stream.py','phone_tracker.py','duration_phone.py','sofa-causal-plan-v1.json','capture_pcm.py','sofa-capture-amendment-v1.json')]
    originals.append(HERE.parent/'online-ctc/acoustic.py')
    originals.append(HERE/'sofa-silence-amendment-v1.json')
    for original in originals:
        target=source/original.name
        if target.exists() and sha256(target)!=sha256(original): raise ValueError('Frozen replay source changed')
        if not target.exists(): shutil.copyfile(original,target)
    experiment={'mode':mode,'plan_sha256':sha256(HERE/'sofa-causal-plan-v1.json'),'contexts':contexts,'jobs':[id for id,_,_ in jobs],
        'source_sha256':{p.name:sha256(p) for p in source.iterdir()},'selection_sha256':sha256(args.selection) if args.selection else None,
        'reference_annotations_read':False,'deadline_epoch':args.deadline,'timing':'One acoustic service perpacket shared across candidates; fullservice charged separately. Disklogging excluded.',
        'reuse_completed_root':str(args.reuse_completed.resolve()) if args.reuse_completed else None}
    exp_path=args.output/'experiment.json'
    if exp_path.exists() and json.loads(exp_path.read_text())!=experiment: raise ValueError('Frozen SOFA experiment changed')
    if not exp_path.exists(): atomic_json(exp_path,experiment)
    frozen=[]; classes=['BACKGROUND','AA','AE','AH','AO','AW','AY','B','CH','D','DH','EH','ER','EY','F','G','HH','IH','IY','JH','K','L','M','N','NG','OW','OY','P','R','S','SH','T','TH','UH','UW','V','W','Y','Z','ZH']
    for identity,audio,lyrics in jobs:
        dirs={v:args.output/v/identity for v in contexts}
        if args.reuse_completed and not any(d.exists() for d in dirs.values()):
            old_root=args.reuse_completed.resolve()
            old_experiment=json.loads((old_root/'experiment.json').read_text())
            if (old_experiment['plan_sha256']!=experiment['plan_sha256'] or old_experiment['contexts']!=contexts
                    or old_experiment['source_sha256']['sofa_stream.py']!='1b2bd226568d8e50ef0d48ce0b5f54a2c6158c02d1aeae866b02b60fbeb1963b'):
                raise ValueError('Reuse restricted to frozen pre-guard SOFA control')
            old_dirs={v:old_root/v/identity for v in contexts}
            old_meta={v:json.loads((d/'run.json').read_text()) for v,d in old_dirs.items() if (d/'run.json').exists()}
            if len(old_meta)==len(contexts) and all(m['status']=='complete' for m in old_meta.values()):
                for v,d in old_dirs.items():
                    m=old_meta[v]
                    if (m['experiment_sha256']!=sha256(old_root/'experiment.json') or m['events_sha256']!=sha256(d/'events.jsonl')
                            or m['audio_sha256']!=sha256(audio) or m['lyrics_sha256']!=sha256(lyrics)):
                        raise ValueError('Completed replay/input changed before reuse')
                    dirs[v].mkdir(parents=True)
                    shutil.copyfile(d/'events.jsonl',dirs[v]/'events.jsonl')
                    shutil.copyfile(d/'pronunciations.json',dirs[v]/'pronunciations.json')
                    m.update(experiment_sha256=sha256(exp_path),reused_from=str(d.relative_to(ROOT)),
                        reused_run_sha256=sha256(d/'run.json'),reuse_reason='Only new branch replaces a formerly fatal constant-mel guard; completed old replay never entered it')
                    atomic_json(dirs[v]/'run.json',m)
        if any(d.exists() for d in dirs.values()):
            for variant,directory in dirs.items():
                meta=json.loads((directory/'run.json').read_text())
                if (meta['status']!='complete' or meta['events_sha256']!=sha256(directory/'events.jsonl')
                        or meta['experiment_sha256']!=sha256(exp_path) or meta['audio_sha256']!=sha256(audio) or meta['lyrics_sha256']!=sha256(lyrics)):
                    raise ValueError('Preserve changed/incomplete SOFA replay before a new attempt')
        else:
            if time()>=args.deadline or shutil.disk_usage(args.output).free<3*1024**3: raise TimeoutError('SOFA deadline/disk')
            lines=[line.strip() for line in lyrics.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
            tokens,line_ids,pronunciations=pronounce(lines,classes)
            trackers={v:Filter(tokens,line_ids,len(lines)) for v in contexts}; cursors={v:0 for v in contexts}; availability={v:0. for v in contexts}
            worker=SofaStream(args.deadline,lookahead=0.)
            metadata={}; sequence=0; started=perf_counter()
            for variant,directory in dirs.items():
                directory.mkdir(parents=True)
                atomic_json(directory/'pronunciations.json',pronunciations)
                metadata[variant]={'status':'running','mode':mode,'variant':variant,'lookahead_seconds':contexts[variant],
                    'lyrics':str(lyrics.resolve()),'lyrics_sha256':sha256(lyrics),'audio_sha256':sha256(audio),'audio_info':audio_info(audio),
                    'model_sha256':worker.model_sha256,'code_revision':worker.code_revision,'experiment_sha256':sha256(exp_path),
                    'startup_roundtrip_seconds':worker.load_seconds,'startup_scope':'verified model readiness, excludes imports; reported separately',
                    'pcm_conversion':'already16kPCM16 unchanged' if audio_info(audio)['sample_rate']==16000 else 'received research resampling then exact extensionworklet clip/PCM16 conversion',
                    'resampling_limit':'Research packet resampling is not the browser continuous resampler',
                    'known_duration_input':False,'playback_delay':0,'reference_annotations_read':False,'deadline_epoch':args.deadline}
                atomic_json(directory/'run.json',metadata[variant])
            try:
                for endpoint,pcm,resample in received_packets(audio,.24):
                    if metadata[next(iter(contexts))]['audio_info']['sample_rate']!=16000:
                        tick=perf_counter(); pcm=render_pcm16(pcm); resample+=perf_counter()-tick
                    _,header=worker.push(pcm)
                    if abs(endpoint-header['prefix_end'])>1/16000+1e-8: raise ValueError('Received packet clock differs')
                    tick=perf_counter(); snapshot=worker.last_window
                    # One host copy of the <=6second window's40class outputs,
                    # shared identically by both context candidates.
                    complete=worker.window_cache
                    transfer=perf_counter()-tick
                    for variant,context in contexts.items():
                        tick=perf_counter(); end=max(0,int(np.floor((header['prefix_end']-context)*44100/128+1e-8)))
                        first=cursors[variant]; left=first-snapshot['origin_frame']; right=end-snapshot['origin_frame']
                        if not 0<=left<=right<=len(complete): raise ValueError('Context requested unavailable received frames')
                        tracker=trackers[variant]
                        for index,frame in enumerate(complete[left:right]): tracker.step(frame,(first+index)*128/44100)
                        cursors[variant]=end
                        prediction=tracker.predict(endpoint); line_probs=line_log_probabilities(tracker).tolist()
                        tracking=perf_counter()-tick
                        service=header['measured_service_seconds']+transfer+resample+tracking
                        start=max(endpoint,availability[variant]); availability[variant]=start+service
                        append_event(dirs[variant]/'events.jsonl',{'sequence':sequence,'prefix_end':endpoint,'window_start':header['window_start'],
                            'window_end':endpoint,'inference_start':start,'inference_seconds':service,'service_seconds':service,
                            'queue_seconds':start-endpoint,'available_at':availability[variant],'acoustic_seconds':header['measured_service_seconds'],
                            'tracking_seconds':tracking,'resample_seconds':resample,'first_frame':first,'new_frames':end-first,
                            'latest_feature_age':endpoint-(end-1)*128/44100 if end else None,'line_log_probabilities':line_probs,**prediction})
                    sequence+=1
                for variant,directory in dirs.items():
                    metadata[variant].update(status='complete',events=sequence,events_sha256=sha256(directory/'events.jsonl'),
                        shared_processing_seconds=perf_counter()-started,peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated())
            except Exception as error:
                for meta in metadata.values(): meta.update(status='failed',error=f'{type(error).__name__}: {error}')
                raise
            finally:
                for variant,directory in dirs.items(): atomic_json(directory/'run.json',metadata[variant])
                del worker; torch.cuda.empty_cache()
            print(json.dumps({'id':identity,'events':sequence,'contexts':list(contexts),'seconds':perf_counter()-started}),flush=True)
        for variant,directory in dirs.items():
            frozen.append({'id':identity,'variant':variant,'output':str(directory.relative_to(ROOT)),
                'run_sha256':sha256(directory/'run.json'),'prediction_sha256':sha256(directory/'events.jsonl')})
        if sum(p.stat().st_size for p in args.output.rglob('*') if p.is_file())>128*1024**2: raise ValueError('SOFA prediction output cap')
    path=args.output/'frozen.json'
    if path.exists() and json.loads(path.read_text())!=frozen: raise ValueError('Frozen SOFA predictions changed')
    if not path.exists(): atomic_json(path,frozen)
    print(f'All{len(frozen)}predictions frozen before timing evaluation',flush=True)


if __name__=='__main__':
    with process_lock(HERE.parent/'cached-alignment/results/legacy.lock'):
        with process_lock(HERE.parent/'streaming-alignment/results/gpu.lock'): main()
