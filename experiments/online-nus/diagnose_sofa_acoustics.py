"""Offline future-context acoustic diagnostic on MODEL-labeled validation only."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter,time
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch
from prepare_muljam import HERE,atomic_json,sha256
from sofa_stream import SofaStream
sys.path.insert(0,str(HERE.parent/'streaming-alignment'))
from recovery import process_lock


def scores(confusion):
    total=int(confusion.sum()); speech=int(confusion[1:].sum()); background=int(confusion[0].sum())
    return {'supervised_frames':total,'teacher_agreement':float(np.trace(confusion)/total),
        'speech_teacher_agreement':float(np.trace(confusion[1:,1:])/speech),
        'background_teacher_agreement':float(confusion[0,0]/background),
        'false_voice':float(confusion[0,1:].sum()/background),'missed_voice':float(confusion[1:,0].sum()/speech)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deadline',type=float,required=True)
    parser.add_argument('--output',type=Path,default=HERE/'results/sofa-acoustic-oracle-v1')
    parser.add_argument('--offline-vocals',action='store_true')
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=False)
    source=args.output/'source'; source.mkdir()
    for name in ('diagnose_sofa_acoustics.py','sofa_stream.py','sofa-acoustic-oracle-plan-v1.json'):
        shutil.copyfile(HERE/name,source/name)
    separation=None
    if args.offline_vocals:
        from demucs.pretrained import get_model
        from demucs.apply import apply_model
        checkpoint=HERE.parent/'lyrics-alignment/.models/torchhub/checkpoints/955717e8-8726e21a.th'
        if not checkpoint.is_file(): raise FileNotFoundError('Existing separator required; no new downloads')
        torch.hub.set_dir(str(checkpoint.parents[1])); torch.manual_seed(0)
        separator=get_model('htdemucs').cuda().eval(); vocal_index=separator.sources.index('vocals')
        separation={'model':'htdemucs','checkpoint_sha256':sha256(checkpoint),'shifts':0,'split':True,'context':'offline future allowed'}
        shutil.copyfile(HERE/'sofa-vocal-oracle-plan-v1.json',source/'sofa-vocal-oracle-plan-v1.json')
    cohort=HERE/'results/muljam-cohort-v1'; teacher=HERE/'results/muljam-dense-teacher-v1'
    selection=json.loads((cohort/'selection.json').read_text()); manifest=json.loads((teacher/'manifest.json').read_text())
    audio_receipts=json.loads((cohort/'mirror/audio-receipts.json').read_text())
    valid=[song for song in selection['songs'] if song['split']=='valid']
    identities={song['id'] for song in valid}; labels={}
    if len(identities)!=10 or manifest['selection_sha256']!=sha256(cohort/'selection.json'): raise ValueError('Fixed validation/teacher selection changed')
    for batch in manifest['batches'].values():
        path=teacher/batch['labels_file']
        if sha256(path)!=batch['labels_sha256']: raise ValueError('Frozen MODEL transition labels changed')
        data=json.loads(path.read_text())
        labels.update({id:np.asarray(values,dtype=np.int64) for id,values in data['labels'].items() if id in identities})
    if set(labels)!=identities: raise ValueError('All10MODEL-labeled validation identities required')
    worker=SofaStream(args.deadline); songs=[]; overall=np.zeros((40,40),dtype=np.int64); parity=None
    torch.cuda.reset_peak_memory_stats()
    for song in valid:
        if time()>=args.deadline: raise TimeoutError('Diagnostic deadline')
        identity=song['id']; audio=cohort/'audio'/identity/'audio.wav'
        if sha256(audio)!=audio_receipts['songs'][identity]['wav_sha256']: raise ValueError('Frozen validation audio changed')
        pcm,rate=sf.read(audio,dtype='float32')
        if rate!=16000 or pcm.ndim!=1: raise ValueError('16kmono validation input required')
        native=resample_poly(pcm,441,160).astype(np.float32)
        target=labels[identity]; counts=np.zeros((40,40),dtype=np.int64); blank=0; observed=0; chunks=[]; started=perf_counter()
        duration=len(pcm)/16000
        for center in np.arange(0,duration,24.):
            if time()>=args.deadline: raise TimeoutError('Diagnostic deadline')
            end=min(duration,center+24.)
            left=int(max(0,center-3)*44100)//512*512
            right=min(len(native),int(np.ceil((end+3)*44100)))
            segment=native[left:right]
            with torch.inference_mode():
                if args.offline_vocals:
                    stereo=torch.from_numpy(segment).cuda()[None].repeat(2,1)
                    mean,scale=stereo.mean(),stereo.std().clamp_min(1e-6)
                    estimates=apply_model(separator,((stereo-mean)/scale)[None],device='cuda',shifts=0,split=True,progress=False,num_workers=0)[0]
                    isolated=(estimates[vocal_index]*scale+mean).mean(0)
                    if len(isolated)!=len(segment): raise ValueError('Offline separator changed native sample grid')
                    segment=isolated.cpu().numpy()
                features=worker.extractor(torch.from_numpy(segment).cuda()[None])
                std=features.std()
                if not torch.isfinite(std) or std<=1e-8: raise ValueError('Constant oracle window; preserve rather than omit')
                features=(features-features.mean())/std
                features=features.repeat_interleave(4,dim=-1).transpose(1,2)
                logits=worker.model.head(worker.model.backbone(features))[0]
                frame_predictions=logits[:,2:].argmax(-1).cpu().numpy()
                ctc=torch.cat([logits[:,[1]],logits[:,3:]],dim=-1).log_softmax(-1)
                if parity is None:
                    expected=worker.window_logits(segment)
                    parity=float((ctc-expected).abs().max())
                    if parity>1e-5: raise ValueError('Independent same-window CTC branch failed')
                ctc_predictions=ctc.argmax(-1).cpu().numpy()
            first=int(np.ceil(center/.03-1e-8)); last=min(len(target),int(np.ceil(end/.03-1e-8)))
            indices=np.arange(first,last); positions=np.floor((indices*.03*44100-left)/128+1e-8).astype(np.int64)
            if positions.min()<0 or positions.max()>=len(frame_predictions): raise ValueError('Oracle grid mismatch')
            selected=target[indices]; known=selected>=0
            np.add.at(counts,(selected[known],frame_predictions[positions[known]]),1)
            blank+=int(np.count_nonzero(ctc_predictions[positions]==0)); observed+=len(positions)
            chunks.append({'central_start':float(center),'central_end':float(end),'analysis_start':left/44100,
                           'analysis_end':right/44100,'teacher_frames':len(indices)})
        if observed!=len(target): raise ValueError('Oracle omitted teacher frames')
        overall+=counts
        row={'id':identity,'metrics':scores(counts),'ctc_blank_occupancy':blank/observed,'ignored_spn_frames':int(np.count_nonzero(target<0)),
            'confusion':counts.tolist(),'chunks':chunks,'compute_seconds':perf_counter()-started,'audio_sha256':sha256(audio)}
        songs.append(row); atomic_json(args.output/f'{identity}.json',row)
        print(json.dumps({k:v for k,v in row.items() if k in ('id','metrics','ctc_blank_occupancy','compute_seconds')}),flush=True)
    receipt={'created_utc':datetime.now(timezone.utc).isoformat(),'plan_commit':'e1094ec',
        'mode':'OFFLINE oracle30scontext on10validation artists, framebranch; unavailable future audio explicitly used',
        'separation':separation,
        'reference_role':'Original NUS MODEL-generated transition labels only; no human annotations/fitting/selection',
        'overall':scores(overall),'confusion':overall.tolist(),'songs':songs,'same_window_ctc_max_log_probability_error':parity,
        'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated(),'model_sha256':worker.model_sha256,
        'teacher_manifest_sha256':sha256(teacher/'manifest.json'),'source_sha256':{p.name:sha256(p) for p in source.iterdir()},
        'quality_limit':'Teacher may be wrong; this is silver phone agreement, not true line accuracy or first-listen latency'}
    atomic_json(args.output/'receipt.json',receipt)
    print(json.dumps({'overall':receipt['overall'],'same_window_parity':parity,'peak_gpu_allocated_bytes':receipt['peak_gpu_allocated_bytes']}),flush=True)


if __name__=='__main__':
    with process_lock(HERE.parent/'streaming-alignment/results/gpu.lock'): main()
