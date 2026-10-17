"""Prepare exposed regression audio and plain lyrics; no reference reads.

Matches the archived NUS240ms received-block resampler, then mirrors capture
PCM16 quantization. Each prepared packet depends only on its received block.
Frozen baseline float input predates PCM16 rounding; do not claim byte identity.
"""
import argparse
import json
import math
from pathlib import Path
import shutil
from time import time
import wave
import numpy as np
from scipy.signal import resample_poly
from data import ROOT,atomic_json,sha256

CASES=('jam01','jam02','eval01','eval05','fresh08')


def received_pcm16(handle):
    rate,channels=handle.getframerate(),handle.getnchannels()
    if handle.getsampwidth()!=2 or handle.getcomptype()!='NONE':raise ValueError('Expected PCM16 source')
    count=round(rate*.24)
    if abs(count/rate-.24)>1e-9:raise ValueError('Native sample grid cannot support240ms cadence')
    divisor=math.gcd(rate,16000)
    while raw:=handle.readframes(count):
        samples=np.frombuffer(raw,dtype='<i2').reshape(-1,channels)
        mono=samples.astype(np.float32).mean(1)/32768
        values=resample_poly(mono,16000//divisor,rate//divisor).astype(np.float32)
        clipped=np.clip(values.astype(np.float64),-1,1)
        # JS Math.round plus the production worklet's asymmetric PCM16 scale.
        pcm=np.floor(clipped*np.where(clipped<0,32768.,32767.)+.5).astype('<i2')
        yield pcm


def prepare(args):
    args.output.mkdir(parents=True,exist_ok=False);shutil.copyfile(__file__,args.output/'prepare-source.py')
    manifest={'schema':1,'source_sha256':sha256(__file__),'role':'previously exposed regression only',
              'reference_payloads_read':False,'quantization':'production PCM16; archived NUS input was float before rounding',
              'resampling':'independent240ms received blocks; no global normalization/future block lookahead',
              'status':'running','songs':[]}
    for name in CASES:
        if time()>=args.deadline:raise TimeoutError('Work-period deadline')
        baseline=ROOT/'experiments/online-nus/results'/f'{name}-fulllex-weighted-forward-v10'
        run=json.loads((baseline/'run.json').read_text());lyrics=Path(run['lyrics']);audio=lyrics.with_name('audio.wav')
        if (run['status']!='complete' or sha256(audio)!=run['audio_sha256']
                or sha256(lyrics)!=run['lyrics_sha256'] or sha256(baseline/'events.jsonl')!=run['events_sha256']):
            raise ValueError('Exposed baseline identity changed')
        directory=args.output/name;directory.mkdir();shutil.copyfile(lyrics,directory/'lyrics.txt')
        with wave.open(str(audio)) as source,wave.open(str(directory/'audio.wav'),'wb') as target:
            target.setnchannels(1);target.setsampwidth(2);target.setframerate(16000)
            counts=[]
            for pcm in received_pcm16(source):target.writeframes(pcm.tobytes());counts.append(len(pcm))
        with wave.open(str(directory/'audio.wav')) as handle:duration=handle.getnframes()/16000
        manifest['songs'].append({'id':name,'audio_source':str(audio),'native_audio_sha256':run['audio_sha256'],
            'baseline_run_sha256':sha256(baseline/'run.json'),'baseline_events_sha256':run['events_sha256'],
            'prepared_audio_sha256':sha256(directory/'audio.wav'),'lyrics_sha256':sha256(directory/'lyrics.txt'),
            'native_duration_seconds':run['audio_info']['duration_seconds'],'prepared_duration_seconds':duration,
            'packets':len(counts),'final_packet_samples':counts[-1]})
        atomic_json(args.output/'manifest.json',manifest)
    manifest['status']='complete';atomic_json(args.output/'manifest.json',manifest)
    print(json.dumps({'prepared':len(manifest['songs']),'reference_payloads_read':False}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--deadline',type=float,required=True);prepare(parser.parse_args())
