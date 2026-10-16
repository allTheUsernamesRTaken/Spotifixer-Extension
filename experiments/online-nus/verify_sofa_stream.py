"""Actual capture-prefix/future replacement and window parity, no lyrics."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import soundfile as sf
import torch
from prepare_muljam import HERE,ROOT,atomic_json,sha256
from sofa_stream import SofaStream
sys.path.insert(0,str(HERE.parent/'streaming-alignment'))
from recovery import process_lock


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deadline',type=float,required=True)
    parser.add_argument('--output',type=Path,default=HERE/'results/sofa-stream-contract-v2')
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=False)
    for name in ('sofa_stream.py','verify_sofa_stream.py'):
        shutil.copyfile(HERE/name,args.output/name)
    fixture=ROOT/'local_sync/.state/qa-1792124703184/jobs/645a5ebc4ba3c76e89c2290f/audio.wav'
    pcm,rate=sf.read(fixture,frames=12*16000,dtype='float32')
    if rate!=16000 or pcm.ndim!=1: raise ValueError('Actual16kmono saved tabcapture required')
    receipts=[]
    for lookahead in (0.,.24):
        runs=[]
        for change in (False,True):
            worker=SofaStream(args.deadline,lookahead=lookahead)
            frames=[]; before=[]; services=[]; ages=[]; parity_error=None
            torch.cuda.reset_peak_memory_stats()
            for first in range(0,len(pcm),3840):
                chunk=pcm[first:first+3840]
                if change and first>=6*16000: chunk=np.zeros_like(chunk)
                output,header=worker.push(chunk); frames.append(output); services.append(header['measured_service_seconds'])
                if header['prefix_end']<=6+1e-8: before.append(output)
                if header['latest_feature_age'] is not None: ages.append(header['latest_feature_age'])
                if not change and parity_error is None and len(output):
                    snapshot=worker.last_window
                    independent=worker.window_logits(snapshot['native_pcm'])[snapshot['left']:snapshot['right']].cpu().numpy()
                    parity_error=float(np.abs(independent-output).max())
                if header['frames'] and (header['first_frame']+header['frames']-1)*header['frame_seconds']>header['prefix_end']+1e-9:
                    raise ValueError('Future emitted acoustic frame')
            all_values=np.concatenate(frames); prefix=np.concatenate(before)
            runs.append({'future_changed':change,'frames':len(all_values),'prefix_frames':len(prefix),
                'prefix_sha256':hashlib.sha256(prefix.tobytes()).hexdigest(),'all_sha256':hashlib.sha256(all_values.tobytes()).hexdigest(),
                'load_seconds':worker.load_seconds,'first_service_seconds':services[0],'warm_service_p50':float(np.quantile(services[1:],.5)),
                'warm_service_p95':float(np.quantile(services[1:],.95)),'max_service_seconds':max(services),'total_service_seconds':sum(services),
                'latest_feature_age_p95':float(np.quantile(ages,.95)),'retained_pcm_samples':len(worker.pcm),
                'independent_same_window_max_error':parity_error,'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated()})
            atomic_json(args.output/f'lookahead-{lookahead}-changed-{change}.json',runs[-1])
            del worker; torch.cuda.empty_cache()
        if (runs[0]['prefix_sha256']!=runs[1]['prefix_sha256'] or runs[0]['all_sha256']==runs[1]['all_sha256']
                or runs[0]['independent_same_window_max_error']!=0 or max(r['retained_pcm_samples'] for r in runs)>8*16000):
            raise ValueError('Streaming contract failed')
        receipts.append({'lookahead_seconds':lookahead,'passed':True,'runs':runs})
    silence=[]
    quiet_fixture=HERE/'results/muljam-cohort-v1/audio/mj398190/audio.wav'
    quiet,quiet_rate=sf.read(quiet_fixture,frames=3840,dtype='float32')
    if quiet_rate!=16000: raise ValueError('Quiet fixture sample rate changed')
    for name,packet in [('exactzero',np.zeros(3840,dtype=np.float32)),('observed_one_quantum',quiet)]:
        worker=SofaStream(args.deadline,lookahead=0.)
        values,header=worker.push(packet)
        if not np.isfinite(values).all() or not np.all(values.argmax(-1)==0) or not np.allclose(values[:,0],0,atol=1e-7):
            raise ValueError('Quiet received packet did not safely emit blank observations')
        silence.append({'name':name,'frames':len(values),'prefix_end':header['prefix_end'],
                        'finite_blank':True,'nonzero_pcm_samples':int(np.count_nonzero(packet))})
        del worker; torch.cuda.empty_cache()
    receipt={'passed':True,'silence_contracts':silence,'mode':'actual saved16ktabcapture received12seconds, no reference/lyric input',
             'fixture_sha256':sha256(fixture),'checks':receipts,'source_sha256':{name:sha256(HERE/name) for name in ('sofa_stream.py','verify_sofa_stream.py')},
             'limits':'Window-end acoustics and rolling normalization may reduce quality; protocol tests are not line accuracy or live Spotify evidence'}
    atomic_json(args.output/'receipt.json',receipt); print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    with process_lock(HERE.parent/'streaming-alignment/results/gpu.lock'): main()
