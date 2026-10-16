"""Actual controlled-capture prefix/parity checks for both selected adaptations."""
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
from sofa_adapted import SofaAdapted
from sofa_heads import CLASSES
from sofa_edge import EdgeFilter,verify_edge
from phone_tracker import pronounce
sys.path.insert(0,str(HERE.parent/'streaming-alignment'))
from recovery import process_lock


def digest(value): return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training',type=Path,default=HERE/'results/sofa-adaptation-v1')
    parser.add_argument('--output',type=Path,default=HERE/'results/sofa-adapted-contract-v1')
    parser.add_argument('--deadline',type=float,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=False)
    sources=('verify_sofa_adapted.py','sofa_adapted.py','sofa_heads.py','sofa_stream.py','sofa_edge.py','sofa-line-gap-amendment-v1.json')
    for name in sources: shutil.copyfile(HERE/name,args.output/name)
    fixture=ROOT/'local_sync/.state/qa-1792124703184/jobs/645a5ebc4ba3c76e89c2290f/audio.wav'
    pcm,rate=sf.read(fixture,frames=12*16000,dtype='float32')
    if rate!=16000 or pcm.ndim!=1: raise ValueError('Actual controlled16kmono capture required')
    _,_,words=pronounce(['Fireflies dancing through the night','I watch them lighting up the sky'],CLASSES)
    checked=[]
    for kind in ('head','full'):
        runs=[]
        for change in (False,True):
            worker=SofaAdapted(args.deadline,args.training,kind); tracker=EdgeFilter(words,CLASSES,2)
            prefix=[]; all_values=[]; states=[]; services=[]; next_frame=0; parity=None
            torch.cuda.reset_peak_memory_stats()
            for first in range(0,len(pcm),3840):
                chunk=pcm[first:first+3840].copy()
                if change and first>=6*16000: chunk[:]=0.
                heads,header=worker.push(chunk); services.append(header['measured_service_seconds'])
                if header['first_frame']!=next_frame: raise ValueError('Duplicate/gapped adapted emissions')
                for i,(frame,edge) in enumerate(zip(heads['frame'],heads['edge'])):
                    t=(next_frame+i)*128/44100
                    if t>header['prefix_end']-.24+1e-8: raise ValueError('Future adapted emission')
                    tracker.step(frame,t,float(edge))
                next_frame+=header['frames']
                combined=np.c_[heads['frame'],heads['edge']]; all_values.append(combined)
                if header['prefix_end']<=6+1e-8: prefix.append(combined); states.append(digest(tracker.mass))
                if parity is None:
                    with torch.inference_mode():
                        mel=worker.extractor(worker.analysis_waveform); std=mel.std()
                        if std>1e-8:
                            mel=((mel-mel.mean())/std).repeat_interleave(4,dim=-1).transpose(1,2)
                            raw=worker.model.head(worker.model.backbone(mel))[0]
                            parity=max(float(np.abs(raw[:,2:].log_softmax(-1).cpu().numpy()-worker.frame_cache).max()),
                                float(np.abs(((raw[:,0].sigmoid()-.1)/.8).clamp(0,1).cpu().numpy()-worker.edge_cache).max()))
                if len(worker.pcm)>8*16000: raise ValueError('Unbounded received history')
            row={'kind':kind,'changed_future':change,'prefix_sha256':digest(np.concatenate(prefix)),
                'all_sha256':digest(np.concatenate(all_values)),'prefix_tracker_states':states,'same_window_head_max_error':parity,
                'warm_service_p95':float(np.quantile(services[1:],.95)),'startup_seconds':worker.load_seconds,
                'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated(),'adaptation':worker.adaptation}
            atomic_json(args.output/f'{kind}-changed-{change}.json',row); runs.append(row)
            del worker; torch.cuda.empty_cache()
        if (runs[0]['prefix_sha256']!=runs[1]['prefix_sha256'] or runs[0]['all_sha256']==runs[1]['all_sha256']
                or runs[0]['prefix_tracker_states']!=runs[1]['prefix_tracker_states']
                or any(r['same_window_head_max_error']!=0 for r in runs)):
            raise ValueError('Adapted prefix/parity contract failed')
        checked.append({'kind':kind,'passed':True,'runs':runs})
    receipt={'passed':True,'mode':'Actual controlled-browser CSD capture received-prefix/source parity, not lyric accuracy or live Spotify',
        'checks':checked,'graph':verify_edge(),'fixture_sha256':sha256(fixture),
        'training_receipt_sha256':sha256(args.training/'receipt.json'),'source_sha256':{n:sha256(HERE/n) for n in sources}}
    atomic_json(args.output/'receipt.json',receipt); print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    with process_lock(HERE.parent/'streaming-alignment/results/gpu.lock'): main()
