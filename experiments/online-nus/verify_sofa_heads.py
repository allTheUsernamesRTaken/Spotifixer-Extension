"""Received-only SOFA joint-head/edge contracts on actual saved tabcapture."""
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
from sofa_heads import SofaHeads,CLASSES
from sofa_edge import EdgeFilter,verify_edge
from phone_tracker import Filter,pronounce
sys.path.insert(0,str(HERE.parent/'streaming-alignment'))
from recovery import process_lock


def digest(values): return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deadline',type=float,required=True)
    parser.add_argument('--output',type=Path,default=HERE/'results/sofa-head-contract-v1')
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=False)
    sources=('sofa_heads.py','sofa_edge.py','sofa_stream.py','verify_sofa_heads.py','sofa-frame-plan-v1.json')
    for name in sources: shutil.copyfile(HERE/name,args.output/name)
    fixture=ROOT/'local_sync/.state/qa-1792124703184/jobs/645a5ebc4ba3c76e89c2290f/audio.wav'
    pcm,rate=sf.read(fixture,frames=12*16000,dtype='float32')
    if rate!=16000 or pcm.ndim!=1: raise ValueError('Actual 16kmono capture required')
    lines=['Fireflies dancing through the night','I watch them lighting up the sky']
    tokens,line_ids,words=pronounce(lines,CLASSES); checks=[]
    for vocals in (False,True):
        runs=[]
        for change in (False,True):
            worker=SofaHeads(args.deadline,vocals=vocals)
            trackers={'ctc':Filter(tokens,line_ids,2),'edge':EdgeFilter(words,CLASSES,2)}
            prefix=[]; outputs=[]; states=[]; services=[]; next_frame=0; parity=None
            torch.cuda.reset_peak_memory_stats()
            for first in range(0,len(pcm),16000):
                packet=pcm[first:first+16000].copy()
                if change and first>=6*16000: packet[:]=0.
                heads,header=worker.push(packet); services.append(header['measured_service_seconds'])
                if header['first_frame']!=next_frame: raise ValueError('Repeated/gapped frames')
                for i,(ctc,frame,edge) in enumerate(zip(heads['ctc'],heads['frame'],heads['edge'])):
                    t=(header['first_frame']+i)*header['frame_seconds']
                    if t>header['prefix_end']-.24+1e-8: raise ValueError('Unreceived future frame')
                    trackers['ctc'].step(ctc,t); trackers['edge'].step(frame,t,float(edge))
                next_frame+=header['frames']
                combined=np.c_[heads['ctc'],heads['frame'],heads['edge']]
                outputs.append(combined)
                if header['prefix_end']<=6+1e-8:
                    prefix.append(combined)
                    states.append({key:digest(value.mass) for key,value in trackers.items()})
                if parity is None:
                    # Independently recompute original heads on the exact
                    # received waveform, outside window_logits implementation.
                    with torch.inference_mode():
                        mel=worker.extractor(worker.analysis_waveform)
                        std=mel.std()
                        if std>1e-8:
                            mel=((mel-mel.mean())/std).repeat_interleave(4,dim=-1).transpose(1,2)
                            raw=worker.model.head(worker.model.backbone(mel))[0]
                            expected_frame=raw[:,2:].log_softmax(-1).cpu().numpy()
                            expected_ctc=torch.cat([raw[:,[1]],raw[:,3:]],-1).log_softmax(-1).cpu().numpy()
                            expected_edge=((raw[:,0].sigmoid()-.1)/.8).clamp(0,1).cpu().numpy()
                            parity=max(float(np.abs(expected_frame-worker.frame_cache).max()),
                                float(np.abs(expected_ctc-worker.window_cache).max()),float(np.abs(expected_edge-worker.edge_cache).max()))
                        elif not all(np.isfinite(heads[key]).all() for key in heads) or not np.all(heads['frame'].argmax(-1)==0):
                            raise ValueError('Separated constant window must safely emit background')
                if len(worker.pcm)>8*16000: raise ValueError('Unbounded raw received history')
            run={'changed_future':change,'prefix_sha256':digest(np.concatenate(prefix)),
                'all_sha256':digest(np.concatenate(outputs)),'prefix_tracker_states':states,
                'original_head_max_error':parity,'startup_seconds':worker.load_seconds,
                'first_service_seconds':services[0],'warm_service_p95':float(np.quantile(services[1:],.95)),
                'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated(),'separation':worker.separation}
            runs.append(run); atomic_json(args.output/f'vocals-{vocals}-changed-{change}.json',run)
            del worker; torch.cuda.empty_cache()
        if (runs[0]['prefix_sha256']!=runs[1]['prefix_sha256'] or runs[0]['all_sha256']==runs[1]['all_sha256']
                or runs[0]['prefix_tracker_states']!=runs[1]['prefix_tracker_states']
                or any(run['original_head_max_error']!=0 for run in runs)):
            raise ValueError('Future invariance/sensitivity or original-head parity failed')
        checks.append({'vocals':vocals,'passed':True,'runs':runs})
    worker=SofaHeads(args.deadline)
    heads,header=worker.push(np.zeros(16000,dtype=np.float32))
    if not all(np.isfinite(heads[key]).all() for key in heads) or not np.all(heads['frame'].argmax(-1)==0):
        raise ValueError('Finite silence/background contract failed')
    result={'passed':True,'mode':'actual saved capture-prefix contracts, no timing annotations',
        'graph':verify_edge(),'checks':checks,'silence_frames':header['frames'],'fixture_sha256':sha256(fixture),
        'source_sha256':{name:sha256(HERE/name) for name in sources},
        'limits':'Protocol and source parity only; no line accuracy or live browser claim'}
    atomic_json(args.output/'receipt.json',result); print(json.dumps(result),flush=True)


if __name__=='__main__':
    with process_lock(HERE.parent/'streaming-alignment/results/gpu.lock'): main()
