"""Acquire the three pinned CSD format examples for source/audition checks only.

Preserve original44.1k WAVs and all paired human-author labels. Produce16k mono
PCM without record-wide normalization or shifted labels. No training is done.
"""
import argparse
import io
import json
from pathlib import Path
import shutil
from time import time
import wave
import zipfile
import numpy as np
from scipy.signal import resample_poly
from data import HERE,atomic_json,sha256
from inspect_csd import PublicRangeFile
from recovery import utc_now


def normalized_pcm(raw):
    with wave.open(io.BytesIO(raw)) as audio:
        rate=audio.getframerate();channels=audio.getnchannels();width=audio.getsampwidth();frames=audio.getnframes()
        if (rate,width)!=(44100,2) or channels not in (1,2):raise ValueError('Unexpected original CSD audio format; preserve source and inspect')
        pcm=np.frombuffer(audio.readframes(frames),dtype='<i2').reshape(-1,channels).astype(np.float64).mean(axis=1)/32768
    converted=resample_poly(pcm,160,441);clipped=int(np.sum((converted>=1)|(converted<-1)))
    values=np.clip(np.rint(converted*32768),-32768,32767).astype('<i2')
    output=io.BytesIO()
    with wave.open(output,'wb') as audio:
        audio.setnchannels(1);audio.setsampwidth(2);audio.setframerate(16000);audio.writeframes(values.tobytes())
    return output.getvalue(),{'source_rate':rate,'source_channels':channels,'source_width':width,'source_frames':frames,
        'source_duration_seconds':frames/rate,'prepared_samples':len(values),'prepared_duration_seconds':len(values)/16000,
        'clipped_samples':clipped,'conversion':'fixed scipy resample_poly160/441 after mean downmix; round to PCM16; no record-wide gain or time shift; training/audit asset, not a received resampling benchmark'}


def acquire(args):
    if time()>=args.deadline:raise TimeoutError('Work-period deadline')
    inspection=json.loads((args.inspection/'inspection.json').read_text());index=json.loads((args.inspection/'zip-index.json').read_text())
    if inspection['status']!='complete' or inspection['license_metadata']!={'id':'cc-by-nc-sa-4.0'}:raise ValueError('Expected inspected public CSD version/terms')
    source=inspection['source_archive'];ids=inspection['example_recording_ids']
    members=[row for row in index if 'english' in Path(row['path']).parts and Path(row['path']).suffix.lower()=='.wav' and Path(row['path']).stem in ids]
    if len(members)!=3 or len({Path(row['path']).stem for row in members})!=3:raise ValueError('Incomplete exact recording/label sample')
    estimate=2*sum(row['bytes'] for row in members)+16*1024**2
    args.output.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(args.output).free-estimate<5*1024**3:raise OSError('Estimated original+prepared assets leave less than5GiB headroom')
    sources={name:sha256(HERE/name) for name in ('acquire_csd_sample.py','inspect_csd.py')}
    contract={'inspection_sha256':sha256(args.inspection/'inspection.json'),'index_sha256':sha256(args.inspection/'zip-index.json'),
        'recording_ids':ids,'source_archive':source,'source_sha256':sources,'storage_estimate_bytes':estimate}
    manifest=args.output/'manifest.json'
    if manifest.exists():
        run=json.loads(manifest.read_text())
        if run['contract']!=contract:raise ValueError('Changed sample acquisition contract')
        if run['status']=='complete':raise FileExistsError('Completed sample immutable')
    else:
        for name in sources:shutil.copyfile(HERE/name,args.output/name)
        run={'schema':1,'status':'preparing','started_at':utc_now(),'contract':contract,'recordings':[],
            'source':'https://zenodo.org/records/4916302','terms':'CC BY-NC-SA4.0, noncommercial research; preserve attribution and singer restrictions; no external sharing authorized',
            'label_provenance':'author manual note/syllable calibration and phonetic sequences; NOT individual phone-time annotation',
            'train_eligible':False,'meaning':'three exact source pairs for structural/physical/listening audit, not a fitted corpus'}
        atomic_json(manifest,run)
    transfer_budget=sum(row['compressed_bytes'] for row in members)+4*1024**2
    archive=PublicRangeFile(source['links']['self'],source['size'],args.deadline,max_bytes=transfer_budget)
    with zipfile.ZipFile(archive) as zipped:
        for member in members:
            identity=Path(member['path']).stem;existing=next((r for r in run['recordings'] if r['id']==identity),None)
            if existing:
                if any(sha256(args.output/existing['directory']/name)!=digest for name,digest in existing['hashes'].items()):raise ValueError('Preserved source/prepared sample changed')
                continue
            target=args.output/identity;target.mkdir(exist_ok=False)
            info=zipped.getinfo(member['path'])
            if info.CRC!=member['CRC32'] or info.file_size!=member['bytes']:raise ValueError('Pinned ZIP member identity changed')
            raw=zipped.read(info);(target/'source.wav').write_bytes(raw)
            prepared,clock=normalized_pcm(raw);(target/'audio.wav').write_bytes(prepared);del raw,prepared
            hashes={name:sha256(target/name) for name in ('source.wav','audio.wav')}
            for path,details in inspection['label_samples'].items():
                source_path=Path(path)
                if source_path.stem!=identity and source_path.name!='metadata.json':continue
                original=args.inspection/'label-examples'/source_path
                if sha256(original)!=details['sha256']:raise ValueError('Human source label changed')
                kind=source_path.parent.name;name=kind+source_path.suffix if source_path.name!='metadata.json' else 'metadata.json'
                shutil.copyfile(original,target/name);hashes[name]=sha256(target/name)
            row={'id':identity,'directory':identity,'original_member':member,'hashes':hashes,**clock}
            run['recordings'].append(row);run.update(status='running');atomic_json(manifest,run)
    run.update(status='complete',finished_at=utc_now(),archive_bytes_received=archive.bytes,range_requests=archive.requests,
        etag=archive.etag,no_time_labels_modified=True,no_model_generated_labels=True)
    atomic_json(manifest,run);print(json.dumps({'status':run['status'],'recordings':len(run['recordings']),
        'source_bytes':sum(r['original_member']['bytes'] for r in run['recordings']),'download_bytes':archive.bytes}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('inspection','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--deadline',type=float,required=True);acquire(parser.parse_args())
