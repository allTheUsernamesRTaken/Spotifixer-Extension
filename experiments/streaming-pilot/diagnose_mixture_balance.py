"""Training-only studio source energy diagnosis, without model-generated labels.

The mixture-minus-vocal residual is an approximation, not a new isolated stem.
No inference feature, human activity label or annotation correction is emitted.
"""
import argparse
import json
from pathlib import Path
from time import time
import wave
import numpy as np
from data import atomic_json,sha256
from recovery import utc_now


def audio(path):
    with wave.open(str(path)) as handle:
        if (handle.getframerate(),handle.getnchannels(),handle.getsampwidth())!=(16000,1,2):
            raise ValueError('Expected original normalized16k mono PCM16 source clock')
        return np.frombuffer(handle.readframes(handle.getnframes()),dtype='<i2').astype(np.float32)/32768


def stats(rows):
    if not rows:raise ValueError('No source energy windows')
    return {'windows':len(rows),'seconds':len(rows)*.5,
        'quantile_db':dict(zip(('p05','p25','p50','p75','p95'),map(float,np.quantile(rows,[.05,.25,.5,.75,.95])))),
        'fraction_below_minus5db':float(np.mean(np.asarray(rows)<-5.)),
        'fraction_below_minus10db':float(np.mean(np.asarray(rows)<-10.))}


def diagnose(root,output,deadline):
    if output.exists():raise FileExistsError('Preserve previous source diagnosis')
    manifest_path=root/'manifest.json';manifest=json.loads(manifest_path.read_text())
    if manifest['status']!='complete':raise ValueError('Incomplete original source preparation')
    records=[];values=[];active=[];hashes={}
    for song in manifest['songs']:
        if time()>=deadline:raise TimeoutError('Work-period deadline')
        if song['split']!='train':continue
        directory=(root/song['directory']).resolve()
        if not directory.is_relative_to(root.resolve()):raise ValueError('Source outside corpus')
        parts={name:directory/name for name in ('audio.wav','original-vocals.wav','sections.json')}
        hashes[song['id']]={name:sha256(path) for name,path in parts.items()}
        if hashes[song['id']]!={name:song['hashes'][name] for name in parts}:raise ValueError('Original source changed')
        mix=audio(parts['audio.wav']);vocal=audio(parts['original-vocals.wav'])
        if len(mix)!=len(vocal):raise ValueError('Original source clocks differ')
        residual=mix-vocal;snrs=[];act=[]
        for section in json.loads(parts['sections.json'].read_text()):
            if not section['clean_ctc_candidate']:continue
            left=int(np.ceil(section['start']*2))*8000;right=int(np.floor(section['end']*2))*8000
            for first in range(left,right-7999,8000):
                voice_rms=float(np.sqrt(np.mean(vocal[first:first+8000].astype(np.float64)**2)))
                residual_rms=float(np.sqrt(np.mean(residual[first:first+8000].astype(np.float64)**2)))
                if min(voice_rms,residual_rms)<=1e-6:continue
                db=float(20*np.log10(voice_rms/residual_rms));snrs.append(db)
                if voice_rms>=.015:act.append(db)
        records.append({'id':song['id'],'text_halfsecond_windows':len(snrs),'vocal_rms_gte_015_windows':len(act)})
        values.extend(snrs);active.extend(act)
    report={'schema':1,'status':'complete','recorded_at':utc_now(),'scope':'training-only original studio source energy, no model or test data',
        'manifest_sha256':sha256(manifest_path),'source_sha256':sha256(Path(__file__)), 'source_hashes':hashes,'records':records,
        'all_author_text_windows':stats(values),'source_vocal_rms_gte_015':stats(active),
        'limitations':'mix minus original co-packaged vocal is an approximate accompaniment residual, not isolated-stem ground truth; AAC mixing/bleed/correlation affect energy; source energy is not a human singing label or inference feature; half-second windows inside coarse author text sections; not a literal match to augmentation requests that use a .015 RMS floor'}
    atomic_json(output,report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--deadline',type=float,required=True);args=parser.parse_args()
    report=diagnose(args.corpus,args.output,args.deadline)
    print(json.dumps({key:report[key] for key in ('all_author_text_windows','source_vocal_rms_gte_015')}),flush=True)
