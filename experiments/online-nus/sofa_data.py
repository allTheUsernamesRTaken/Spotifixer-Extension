"""Received-window training inputs from fixed MODEL labels; no human references."""
import json
from math import floor
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
from prepare_muljam import HERE,sha256

SELECTION='a174ee2b2958dc8a802e2a6854269b37ff87fb717e40c3876b7b1410427dae20'
TEACHER='34da93bf5f00af6cb1fe2e5592515813cf0a3a7b4f90f41776128fa41f05d5fb'


def received_window(pcm,samples):
    """Exact SofaStream global phase/window at this supplied prefix endpoint."""
    if not 0<samples<=len(pcm): raise ValueError('Received endpoint outside supplied PCM')
    native_end=samples*44100//16000
    native_start=max(0,((native_end-6*44100)//512)*512)
    input_start=(native_start*160//441)//160*160
    native=resample_poly(pcm[input_start:samples],441,160).astype(np.float32)
    native=native[native_start-input_start*441//160:native_start-input_start*441//160+native_end-native_start]
    if len(native)!=native_end-native_start: raise ValueError('Training received window truncated')
    return native,native_start//128


def triangle_cdf(value):
    value=np.asarray(value)
    return np.where(value<=-1,0.,np.where(value<0,.5*(value+1)**2,
        np.where(value<1,1-.5*(1-value)**2,1.)))


def edge_targets(labels,frames):
    period=128/44100; times=frames*period
    indices=np.floor(times/.03+1e-8).astype(np.int64)
    known=indices<len(labels)
    valid=np.flatnonzero(known); known[valid]=labels[indices[valid]]>=0
    mass=np.zeros(len(frames),dtype=np.float64)
    if not len(frames): return mass.astype(np.float32),known
    first=max(1,int(np.floor((times.min()-.015-2*period)/.03)))
    last=min(len(labels),int(np.ceil((times.max()+.015+2*period)/.03))+1)
    for boundary in range(first,last):
        a,b=(boundary*.03-.015)/period,(boundary*.03+.015)/period
        density=(triangle_cdf(b-(frames+.5))-triangle_cdf(a-(frames+.5)))/(b-a)
        if labels[boundary-1]<0 or labels[boundary]<0: known[density>1e-12]=False
        elif labels[boundary-1]!=labels[boundary]: mass+=density
    if np.any(mass>1+1e-8): raise ValueError('Uncertain edge mass exceeds native probability')
    return (.1+.8*mass).astype(np.float32),known


def targets(labels,samples,origin):
    """Final packet's ready native frames and uncertain MODEL edge targets."""
    endpoint=samples/16000
    end=max(0,floor((endpoint-.24)*44100/128+1e-8))
    first=max(0,floor((endpoint-.48)*44100/128+1e-8))
    frames=np.arange(first,end,dtype=np.int64)
    times=frames*128/44100
    indices=np.floor(times/.03+1e-8).astype(np.int64)
    known=indices<len(labels); phone=np.full(len(frames),-1,dtype=np.int64)
    phone[known]=labels[indices[known]]
    edge,edge_known=edge_targets(labels,frames)
    positions=frames-origin
    if np.any(positions<0): raise ValueError('Ready training frame lost by received window')
    return {'positions':positions,'phones':phone,'edges':edge,'edge_known':edge_known,
            'first_frame':first,'end_frame':end,'endpoint':endpoint}


class Corpus:
    def __init__(self):
        cohort=HERE/'results/muljam-cohort-v1'; teacher=HERE/'results/muljam-dense-teacher-v1'
        if sha256(cohort/'selection.json')!=SELECTION or sha256(teacher/'manifest.json')!=TEACHER:
            raise ValueError('Exact independent cohort and MODEL teacher required')
        selection=json.loads((cohort/'selection.json').read_text())
        manifest=json.loads((teacher/'manifest.json').read_text())
        receipts=json.loads((cohort/'mirror/audio-receipts.json').read_text())
        self.labels={}; self.songs={}; self.ids={'train':[],'valid':[]}
        expected=['BACKGROUND']+selection['classes'][1:]
        for batch in manifest['batches'].values():
            path=teacher/batch['labels_file']
            if sha256(path)!=batch['labels_sha256']: raise ValueError('Frozen MODEL labels changed')
            data=json.loads(path.read_text())
            if data['classes']!=expected: raise ValueError('CMU label order mismatch')
            self.labels.update({id:np.asarray(v,dtype=np.int64) for id,v in data['labels'].items()})
        self.classes=expected
        for song in selection['songs']:
            identity=song['id']; audio=cohort/'audio'/identity/'audio.wav'
            if sha256(audio)!=receipts['songs'][identity]['wav_sha256']: raise ValueError('Frozen training/validation audio changed')
            pcm,rate=sf.read(audio,dtype='float32')
            if rate!=16000 or pcm.ndim!=1 or np.max(np.abs(pcm))>1.001: raise ValueError('16k normalized mono required')
            if identity not in self.labels: raise ValueError('Missing MODEL labels')
            self.songs[identity]=pcm; self.ids[song['split']].append(identity)
        if len(self.ids['train'])!=64 or len(self.ids['valid'])!=10 or len(self.songs)!=74:
            raise ValueError('Exact64/10artist cohort required')
        self.input_bytes=sum(pcm.nbytes for pcm in self.songs.values())

    def example(self,identity,samples):
        native,origin=received_window(self.songs[identity],samples)
        return native,targets(self.labels[identity],samples,origin)

    def sample(self,rng):
        identity=self.ids['train'][int(rng.integers(64))]
        last=len(self.songs[identity])//3840
        packet=int(rng.integers(1,last+1))
        return identity,*self.example(identity,packet*3840)

    def validation_endpoints(self,identity):
        length=len(self.songs[identity])
        return sorted(set(range(6*16000,length,6*16000))|{length})


def verify_targets():
    labels=np.asarray([0,0,1,1,2,-1,2,2,0,0])
    examples=[]; maximum=0.
    # Independently average the upstream rounded-index encoder over each
    # uncertain boundary bin. Do not call the analytic triangle function.
    period=128/44100; expected_mass=np.zeros(400); unknown_mass=np.zeros(400)
    points=20000
    for index in range(1,len(labels)):
        x=((index*.03-.015)+(.03/points)*(np.arange(points)+.5))/period
        rounded=np.round(x).astype(np.int64); fractional=x-rounded
        values=np.bincount(rounded,weights=.5+fractional,minlength=400)/points
        values+=np.bincount(rounded-1,weights=.5-fractional,minlength=400)/points
        if labels[index-1]<0 or labels[index]<0: unknown_mass+=values
        elif labels[index-1]!=labels[index]: expected_mass+=values
    for samples in (3840,7680,11520):
        result=targets(labels,samples,0)
        for frame,phone,edge,known in zip(range(result['first_frame'],result['end_frame']),
                result['phones'],result['edges'],result['edge_known']):
            t=frame*128/44100
            expected=labels[int(t/.03)] if int(t/.03)<len(labels) else -1
            if phone!=expected: raise ValueError('Independent MODEL phone grid failed')
            expected_known=expected>=0 and unknown_mass[frame]<=1e-12
            if bool(known)!=expected_known: raise ValueError('Independent MODEL edge mask failed')
            if known: maximum=max(maximum,abs(float(edge)-(.1+.8*expected_mass[frame])))
        examples.append({'samples':samples,'frames':len(result['positions']),'known_phone_frames':int(np.count_nonzero(result['phones']>=0)),
                         'known_edge_frames':int(np.count_nonzero(result['edge_known']))})
    single=np.r_[np.zeros(20,dtype=np.int64),np.ones(20,dtype=np.int64)]
    edge,_=edge_targets(single,np.arange(400,dtype=np.int64))
    mass_error=abs(float(((edge.astype(np.float64)-.1)/.8).sum())-1)
    if maximum>1e-7 or mass_error>1e-5 or examples[0]['frames']!=0: raise ValueError('Independent MODEL target contract failed')
    return {'passed':True,'examples':examples,'maximum_edge_target_error':maximum,
            'single_boundary_mass_error':mass_error,'independent_quadrature_points_per_boundary':points,
            'checks':['global native frame grid','teacher30ms phones','unit-mass uncertain boundaries','SPN ignore','initial no ready frames']}


if __name__=='__main__': print(json.dumps(verify_targets()))
