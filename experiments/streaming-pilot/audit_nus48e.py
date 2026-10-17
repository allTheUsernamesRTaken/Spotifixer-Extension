"""Physical activity/time triage for published human phone labels.

Energy is not phoneme ground truth. Flag large offset/drift candidates for
exclusion/review, NEVER repair timestamps from this score. Source plot inspection
is a separate scoped check; no whole-corpus human-listening certification.
"""
import argparse
import json
from pathlib import Path
import shutil
from time import time
import wave
import numpy as np
from data import HERE,atomic_json,sha256
from model import STRIDE,RECEPTIVE


def activity_curve(rms,labels,known,max_shift=250,left=None,right=None):
    rms=np.asarray(rms);labels=np.asarray(labels);known=np.asarray(known)
    if rms.shape!=labels.shape or known.shape!=labels.shape or rms.ndim!=1 or len(rms)<2*max_shift+100:
        raise ValueError('Expected enough chronological measured/annotated frames')
    base=np.arange(max(max_shift,left or 0),min(len(rms)-max_shift,right or len(rms)))
    energy=np.log(np.maximum(rms,1e-6))
    scores=[]
    for shift in range(-max_shift,max_shift+1):
        source=base-shift;valid=known[source];x=energy[base[valid]];y=(labels[source[valid]]>0).astype(np.float64)
        if len(x)<100 or min(y.sum(),len(y)-y.sum())<20:
            scores.append(None);continue
        x=x-x.mean();y=y-y.mean();denominator=np.sqrt(np.dot(x,x)*np.dot(y,y))
        scores.append(float(np.dot(x,y)/denominator) if denominator>1e-12 else None)
    zero=scores[max_shift]
    available=[(score,index-max_shift) for index,score in enumerate(scores) if score is not None]
    if zero is None or not available:return {'status':'insufficient_activity_variation'}
    best,shift=max(available)
    return {'status':'measured','zero_correlation':zero,'best_correlation':best,'best_offset_seconds':shift*STRIDE/16000,
        'correlation_gain':best-zero,'frames_in_region':len(base)}


def audit(args):
    manifest=json.loads((args.corpus/'manifest.json').read_text())
    if manifest['status']!='complete':raise ValueError('Prepare source batch completely first')
    args.output.mkdir(parents=True,exist_ok=False);shutil.copyfile(__file__,args.output/'audit-source.py')
    report={'schema':1,'status':'running','corpus_manifest_sha256':sha256(args.corpus/'manifest.json'),
        'method':'label-independent log-RMS versus published phone-presence lag correlation; triage only, no automatic corrections',
        'decision_rule':'exclude when abs(best lag)>.20s and gain>.10 globally or in>=2 thirds; insufficient activity variation needs separate review',
        'source_sha256':sha256(__file__),'label_times_changed':False,'human_phone_accuracy_certified':False,'recordings':[]}
    for row in manifest['songs']:
        if time()>=args.deadline:raise TimeoutError('Work-period deadline')
        directory=args.corpus/row['directory']
        for name in ('audio.wav','targets.npz'):
            if sha256(directory/name)!=row['hashes'][name]:raise ValueError('Prepared source changed')
        with wave.open(str(directory/'audio.wav')) as handle:values=np.frombuffer(handle.readframes(handle.getnframes()),dtype='<i2').astype(np.float64)/32768
        with np.load(directory/'targets.npz',allow_pickle=False) as targets:labels=targets['labels'];known=targets['known']
        starts=np.arange(len(labels))*STRIDE;squared=np.r_[0,np.cumsum(values**2)]
        rms=np.sqrt(np.maximum(0,(squared[starts+RECEPTIVE]-squared[starts])/RECEPTIVE))
        global_curve=activity_curve(rms,labels,known)
        thirds=[activity_curve(rms,labels,known,left=round(i*len(rms)/3),right=round((i+1)*len(rms)/3)) for i in range(3)]
        def suspect(curve):return curve['status']=='measured' and abs(curve['best_offset_seconds'])>.20 and curve['correlation_gain']>.10
        bad=suspect(global_curve) or sum(map(suspect,thirds))>=2
        decision='quarantine_offset_or_drift_candidate' if bad else 'pass_activity_timing_triage' if global_curve['status']=='measured' else 'needs_separate_activity_review'
        report['recordings'].append({'id':row['id'],'split':row['split'],'global':global_curve,'thirds':thirds,'decision':decision})
        atomic_json(args.output/'audit.json',report)
    report['status']='complete';atomic_json(args.output/'audit.json',report)
    print(json.dumps({'decisions':[{k:r[k] for k in ('id','decision','global')} for r in report['recordings']]},indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--deadline',type=float,required=True);audit(parser.parse_args())
