"""Freeze received-only SOFA frontend/head or adapted candidates, no references."""
import argparse
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter,time
import torch
from prepare_muljam import HERE,ROOT,atomic_json,sha256
from sofa_heads import SofaHeads,CLASSES
from sofa_adapted import SofaAdapted
from sofa_edge import EdgeFilter
from phone_tracker import Filter,pronounce
from duration_phone import line_log_probabilities
from capture_pcm import render_pcm16
sys.path.insert(0,str(HERE.parent/'online-ctc'))
from acoustic import received_packets
from engine import audio_info
from recovery import append_event,process_lock

VARIANTS=('raw_ctc','raw_edge','vocals_ctc','vocals_edge')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--selection',type=Path)
    parser.add_argument('--adaptation',type=Path)
    parser.add_argument('--deadline',type=float,required=True)
    args=parser.parse_args(); args.output=args.output.resolve()
    adapted=args.adaptation is not None
    plan=HERE/('sofa-adaptation-plan-v1.json' if adapted else 'sofa-frame-plan-v1.json')
    variants=['head','full'] if adapted else list(VARIANTS)
    contract=HERE/('results/sofa-adapted-contract-v1/receipt.json' if adapted else 'results/sofa-head-contract-v2/receipt.json')
    checked=json.loads(contract.read_text())
    if not checked['passed'] or any(sha256(HERE/name)!=checksum for name,checksum in checked['source_sha256'].items()):
        raise ValueError('Exact passed source/received-prefix contract required')
    if adapted and checked['training_receipt_sha256']!=sha256(args.adaptation/'receipt.json'):
        raise ValueError('Contract used different selected weights')
    cohort=HERE/'results/muljam-cohort-v1'; jobs=[]
    if args.selection:
        selection=json.loads(args.selection.read_text()); variants=[selection['selected']]
        if variants[0] not in (('head','full') if adapted else VARIANTS) or selection['plan_sha256']!=sha256(plan): raise ValueError('Frozen selection required')
        mode='selected regression'
        for identity in ('jam01','jam02','fresh03','fresh08','new01'):
            previous=json.loads((HERE/f'results/transition-map-causal-v2/original/{identity}/run.json').read_text())
            lyrics=Path(previous['lyrics']); jobs.append((identity,lyrics.with_name('audio.wav'),lyrics))
    else:
        mode='validation'
        receipt=json.loads((cohort/'mirror/audio-receipts.json').read_text())
        for row in json.loads((cohort/'selection.json').read_text())['songs']:
            if row['split']!='valid': continue
            audio=cohort/'audio'/row['id']/'audio.wav'
            if sha256(audio)!=receipt['songs'][row['id']]['wav_sha256']: raise ValueError('Fixed validation audio changed')
            jobs.append((row['id'],audio,audio.with_name('lyrics.txt')))
        if len(jobs)!=10 or len({j[0] for j in jobs})!=10: raise ValueError('Exact ten validation identities required')
    args.output.mkdir(parents=True,exist_ok=True); source=args.output/'source'; source.mkdir(exist_ok=True)
    originals=[HERE/name for name in ('replay_sofa_heads.py','sofa_heads.py','sofa_edge.py','sofa_stream.py',
        'phone_tracker.py','duration_phone.py','capture_pcm.py','sofa-frame-plan-v1.json')]
    originals.append(HERE.parent/'online-ctc/acoustic.py')
    if adapted:
        originals.extend(HERE/name for name in ('sofa_adapted.py','sofa-adaptation-plan-v1.json',
            'sofa-edge-label-amendment-v1.json','display-precision-amendment-v1.json','display-precision-union-amendment-v1.json','sofa-line-gap-amendment-v1.json'))
    for original in originals:
        target=source/original.name
        if target.exists() and sha256(target)!=sha256(original): raise ValueError('Frozen source changed; preserve before new attempt')
        if not target.exists(): shutil.copyfile(original,target)
    experiment={'mode':mode,'plan_sha256':sha256(plan),'variants':variants,'jobs':[i for i,_,_ in jobs],
        'source_sha256':{p.name:sha256(p) for p in source.iterdir()},'contract_sha256':sha256(contract),
        'selection_sha256':sha256(args.selection) if args.selection else None,'reference_annotations_read':False,
        'deadline_epoch':args.deadline,'packet_seconds':.24 if adapted else 1.,'lookahead_seconds':.24,
        'adaptation_receipt_sha256':sha256(args.adaptation/'receipt.json') if adapted else None,
        'timing':'Actual frontend/resampling service charged separately to each head plus its tracking and independent queue; disk logging excluded; neural startup separately recorded'}
    exp_path=args.output/'experiment.json'
    if exp_path.exists() and json.loads(exp_path.read_text())!=experiment: raise ValueError('Frozen experiment changed')
    if not exp_path.exists(): atomic_json(exp_path,experiment)
    frozen=[]
    for identity,audio,lyrics in jobs:
        lines=[line.strip() for line in lyrics.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
        tokens,line_ids,words=pronounce(lines,CLASSES); info=audio_info(audio)
        for frontend in (('head','full') if adapted else ('raw','vocals')):
            selected=[v for v in variants if v==frontend] if adapted else [v for v in variants if v.startswith(frontend+'_')]
            if not selected: continue
            directories={v:args.output/v/identity for v in selected}
            if any(d.exists() for d in directories.values()):
                for v,directory in directories.items():
                    meta=json.loads((directory/'run.json').read_text())
                    if (meta['status']!='complete' or meta['events_sha256']!=sha256(directory/'events.jsonl')
                            or meta['experiment_sha256']!=sha256(exp_path) or meta['audio_sha256']!=sha256(audio)
                            or meta['lyrics_sha256']!=sha256(lyrics)):
                        raise ValueError('Preserve incomplete/changed candidate before a new attempt')
            else:
                if time()>=args.deadline or shutil.disk_usage(args.output).free<3*1024**3: raise TimeoutError('SOFA deadline/disk')
                worker=SofaAdapted(args.deadline,args.adaptation,frontend) if adapted else SofaHeads(args.deadline,vocals=frontend=='vocals')
                trackers={v:(Filter(tokens,line_ids,len(lines)) if v.endswith('_ctc') else EdgeFilter(words,CLASSES,len(lines))) for v in selected}
                available={v:0. for v in selected}; metadata={}; started=perf_counter(); sequence=0
                torch.cuda.reset_peak_memory_stats()
                for v,directory in directories.items():
                    directory.mkdir(parents=True); atomic_json(directory/'pronunciations.json',words)
                    metadata[v]={'status':'running','mode':mode,'variant':v,'lyrics':str(lyrics.resolve()),
                        'lyrics_sha256':sha256(lyrics),'audio_sha256':sha256(audio),'audio_info':info,
                        'model_sha256':worker.model_sha256,'code_revision':worker.code_revision,'separation':worker.separation,
                        'adaptation':getattr(worker,'adaptation',None),
                        'experiment_sha256':sha256(exp_path),'startup_roundtrip_seconds':worker.load_seconds,
                        'startup_scope':'model readiness excludes imports; recorded separately',
                        'known_duration_input':False,'playback_delay':0,'reference_annotations_read':False,
                        'resampling_limit':'Received research resampler then exact worklet clip/PCM16 conversion; differs from continuous browser resampling',
                        'deadline_epoch':args.deadline}
                    atomic_json(directory/'run.json',metadata[v])
                try:
                    for endpoint,pcm,resampling in received_packets(audio,.24 if adapted else 1.):
                        if info['sample_rate']!=16000:
                            tick=perf_counter(); pcm=render_pcm16(pcm); resampling+=perf_counter()-tick
                        heads,header=worker.push(pcm)
                        if abs(endpoint-header['prefix_end'])>1/16000+1e-8: raise ValueError('Received packet clock differs')
                        for v,tracker in trackers.items():
                            tick=perf_counter()
                            observations=heads['ctc'] if v.endswith('_ctc') else heads['frame']
                            for index,values in enumerate(observations):
                                t=(header['first_frame']+index)*header['frame_seconds']
                                if v.endswith('_ctc'): tracker.step(values,t)
                                else: tracker.step(values,t,float(heads['edge'][index]))
                            prediction=tracker.predict(endpoint); probs=line_log_probabilities(tracker).tolist()
                            tracking=perf_counter()-tick; service=header['measured_service_seconds']+resampling+tracking
                            start=max(endpoint,available[v]); available[v]=start+service
                            append_event(directories[v]/'events.jsonl',{'sequence':sequence,'prefix_end':endpoint,
                                'window_start':header['window_start'],'window_end':endpoint,'inference_start':start,
                                'inference_seconds':service,'service_seconds':service,'queue_seconds':start-endpoint,
                                'available_at':available[v],'acoustic_seconds':header['measured_service_seconds'],
                                'tracking_seconds':tracking,'resample_seconds':resampling,
                                'first_frame':header['first_frame'],'new_frames':header['frames'],
                                'latest_feature_age':header['latest_feature_age'],'line_log_probabilities':probs,**prediction})
                        sequence+=1
                    for v,directory in directories.items():
                        metadata[v].update(status='complete',events=sequence,events_sha256=sha256(directory/'events.jsonl'),
                            shared_processing_seconds=perf_counter()-started,peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated())
                except Exception as error:
                    for meta in metadata.values(): meta.update(status='failed',error=f'{type(error).__name__}: {error}')
                    raise
                finally:
                    for v,directory in directories.items(): atomic_json(directory/'run.json',metadata[v])
                    del worker; torch.cuda.empty_cache()
                print(json.dumps({'id':identity,'frontend':frontend,'events':sequence,'seconds':perf_counter()-started}),flush=True)
            for v,directory in directories.items():
                frozen.append({'id':identity,'variant':v,'output':str(directory.relative_to(ROOT)),
                    'run_sha256':sha256(directory/'run.json'),'prediction_sha256':sha256(directory/'events.jsonl')})
        if sum(p.stat().st_size for p in args.output.rglob('*') if p.is_file())>128*1024**2: raise ValueError('Prediction output cap')
    target=args.output/'frozen.json'
    if target.exists() and json.loads(target.read_text())!=frozen: raise ValueError('Frozen predictions changed')
    if not target.exists(): atomic_json(target,frozen)
    print(f'All {len(frozen)} predictions frozen before timing scoring',flush=True)


if __name__=='__main__':
    with process_lock(HERE.parent/'streaming-alignment/results/gpu.lock'): main()
