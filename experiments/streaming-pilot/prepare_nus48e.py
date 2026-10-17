"""Acquire exact author-linked sung WAV/phone pairs, preserving original sources.

Research-only source terms in the official README. --pilot prepares four fixed
recordings for format/clock/loss checks; full scope is36train/12dev recordings,
NOT48 independent compositions. No final-test assets, inference or paid service.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import time
import wave
import numpy as np
import requests
from data import HERE,ROOT,atomic_json,sha256
from nus48e import CLASSES,parse_annotations,label_centers
from model import STRIDE,RECEPTIVE
sys.path.insert(0,str(ROOT))
from local_sync.resources import ffmpeg


def prepare(args):
    manifest=json.loads((args.inventory/'manifest.json').read_text())
    if manifest['status']!='complete' or len(manifest['songs'])!=48 or manifest['errors']:
        raise ValueError('Require complete author-linked header/annotation inventory')
    for name in ('nus48e.py',):
        if manifest['source_sha256'][name]!=sha256(HERE/name):raise ValueError('Inventory label policy changed')
    chosen=list(manifest['songs'])
    if args.pilot:
        chosen=[]
        for split in ('train','valid'):
            first=next(r['singer'] for r in manifest['songs'] if r['split']==split)
            chosen.extend(sorted((r for r in manifest['songs'] if r['split']==split and r['singer']==first),key=lambda r:r['id'])[:2])
    expected=sum(r['riff_bytes'] for r in chosen)+sum(round(r['duration_seconds']*16000)*2 for r in chosen)
    if shutil.disk_usage(args.output.parent).free<expected+5*1024**3:raise OSError('Insufficient operating headroom for preserved source+PCM')
    args.output.mkdir(parents=True,exist_ok=False);source=args.output/'source';source.mkdir()
    for name in ('prepare_nus48e.py','nus48e.py'):shutil.copyfile(HERE/name,source/name)
    cache=None
    if args.cache:
        cache=json.loads((args.cache/'manifest.json').read_text())
        if cache['status']!='complete':raise ValueError('Only verified completed source cache accepted')
    report={'schema':1,'status':'running','scope':'four-recording engineering pilot' if args.pilot else 'full36train12dev supplementary sung-phone corpus',
        'inventory_sha256':sha256(args.inventory/'manifest.json'),'selection_sha256':manifest['selection_sha256'],
        'source_sha256':{p.name:sha256(p) for p in source.iterdir()},'classes':CLASSES,
        'label_policy':'center targets directly from manual source intervals; shared/unknown centers and zero-phone neighborhoods masked; no phone times repaired/inferred',
        'annotation_provenance':'sung phones manually annotated by corpus authors/cross-checked; spoken automatic labels excluded',
        'source_access':'author-linked public Drive; research-only README terms/citation retained in public metadata receipt',
        'owner_listening_review':False,'final_test_payloads_opened':False,'songs':[],'expected_source_plus_pcm_bytes':expected}
    atomic_json(args.output/'manifest.json',report);session=requests.Session()
    for row in chosen:
        if time()>=args.deadline:report['status']='deadline_checkpoint';break
        if shutil.disk_usage(args.output).free<5*1024**3:report['status']='storage_checkpoint';break
        directory=args.output/row['id'];directory.mkdir()
        raw=directory/'source.wav';cached=next((r for r in cache['songs'] if r['id']==row['id']),None) if cache else None
        if cached:
            origin=args.cache/cached['directory']/'source.wav'
            if sha256(origin)!=cached['hashes']['source.wav']:raise ValueError('Cached original changed')
            shutil.copyfile(origin,raw)
        else:
            partial=directory/'source.wav.partial'
            with session.get('https://drive.google.com/uc',params={'export':'download','id':row['source_files']['wav']},stream=True,timeout=30) as response:
                response.raise_for_status()
                if 'html' in response.headers.get('Content-Type',''):raise ValueError('Download needs source review; do not bypass restrictions')
                with partial.open('xb') as handle:
                    received=0
                    for block in response.iter_content(1024**2):
                        if time()>=args.deadline:raise TimeoutError('Deadline during source receipt; partial preserved')
                        handle.write(block);received+=len(block)
                        if received>row['riff_bytes']:raise ValueError('Unexpected source length; partial preserved')
            if partial.stat().st_size!=row['riff_bytes']:raise ValueError('Truncated original source; partial preserved')
            partial.rename(raw)
        if raw.stat().st_size!=row['riff_bytes']:raise ValueError('Source container length changed')
        with raw.open('rb') as handle:prefix=handle.read(65536)
        import hashlib
        if hashlib.sha256(prefix).hexdigest()!=row['header_sha256']:raise ValueError('Author source changed since inventory')
        annotation=args.inventory/row['singer']/(row['composition_id']+'.txt')
        if sha256(annotation)!=row['annotation_sha256']:raise ValueError('Author annotation changed')
        shutil.copyfile(annotation,directory/'phones.txt')
        labels=parse_annotations(annotation.read_text(encoding='utf-8-sig'),row['duration_seconds'])
        command=[ffmpeg(),'-nostdin','-n','-hide_banner','-loglevel','error','-threads','2','-i',str(raw)]
        if row['channels']==2:command+=['-af','pan=mono|c0=0.5*c0+0.5*c1']
        elif row['channels']!=1:raise ValueError('Review unsupported channel layout before downmix')
        command+=['-ar','16000','-ac','1','-c:a','pcm_s16le',str(directory/'audio.wav')]
        subprocess.run(command,check=True,timeout=120,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        with wave.open(str(directory/'audio.wav')) as handle:
            if (handle.getframerate(),handle.getnchannels(),handle.getsampwidth())!=(16000,1,2):raise ValueError('Prepared PCM differs')
            count=handle.getnframes();values=np.frombuffer(handle.readframes(count),dtype='<i2').astype(np.float32)/32768
        if abs(count/16000-row['duration_seconds'])>1/16000+1e-8:raise ValueError('Prepared sample clock drift')
        centers=(np.arange(max(0,(count-RECEPTIVE)//STRIDE+1))*STRIDE+RECEPTIVE/2)/16000
        target,known=label_centers(labels,centers)
        np.savez_compressed(directory/'targets.npz',labels=target,known=known)
        starts=np.arange(len(centers))*STRIDE;squared=np.r_[0,np.cumsum(values.astype(np.float64)**2)]
        rms=np.sqrt(np.maximum(0,(squared[starts+RECEPTIVE]-squared[starts])/RECEPTIVE))
        voiced=known&(target>0);silent=known&(target==0)
        stats={'known_fraction':float(known.mean()),'labeled_phone_rms_median':float(np.median(rms[voiced])) if voiced.any() else None,
            'labeled_silence_rms_median':float(np.median(rms[silent])) if silent.any() else None,
            'peak_absolute':float(abs(values).max()),'class_frame_counts':dict(Counter(int(v) for v in target[known]))}
        report['songs'].append({**row,'directory':row['id'],'prepared_samples':count,'prepared_duration_seconds':count/16000,
            'hashes':{p.name:sha256(p) for p in directory.iterdir() if p.is_file()},'audit':stats})
        atomic_json(args.output/'manifest.json',report)
        print(json.dumps({'id':row['id'],'split':row['split'],'known_fraction':stats['known_fraction'],'received':len(report['songs'])}),flush=True)
    if len(report['songs'])==len(chosen):report['status']='complete'
    report['completed_recordings']=len(report['songs'])
    atomic_json(args.output/'manifest.json',report)
    print(json.dumps({'status':report['status'],'recordings':len(report['songs']),'expected_bytes':expected}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--pilot',action='store_true');parser.add_argument('--cache',type=Path)
    parser.add_argument('--deadline',type=float,required=True);prepare(parser.parse_args())
