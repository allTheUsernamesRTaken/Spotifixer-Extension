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
    # Nearest 30ms teacher boundary. Half a teacher frame acknowledges that
    # this supervision does not establish native2.9ms boundary precision.
    boundary=np.floor(times/.03+.5).astype(np.int64)
    edge=np.full(len(frames),.1,dtype=np.float32)
    edge_known=(boundary>0)&(boundary<len(labels))
    valid=np.flatnonzero(edge_known)
    left,right=labels[boundary[valid]-1],labels[boundary[valid]]
    edge_known[valid]=(left>=0)&(right>=0)
    edge[valid[(left>=0)&(right>=0)&(left!=right)]]=.9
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
    for samples in (3840,7680,11520):
        result=targets(labels,samples,0)
        for frame,phone,edge,known in zip(range(result['first_frame'],result['end_frame']),
                result['phones'],result['edges'],result['edge_known']):
            t=frame*128/44100
            expected=labels[int(t/.03)] if int(t/.03)<len(labels) else -1
            if phone!=expected: raise ValueError('Independent MODEL phone grid failed')
            # Enumerate actual teacher changes rather than rounding in this check.
            boundaries=[i*.03 for i in range(1,len(labels)) if abs(t-i*.03)<=.015+1e-10]
            if boundaries:
                index=round(boundaries[0]/.03)
                expected_known=labels[index-1]>=0 and labels[index]>=0
                if bool(known)!=expected_known: raise ValueError('Independent MODEL edge mask failed')
                if known:
                    expected_edge=.9 if labels[index-1]!=labels[index] else .1
                    maximum=max(maximum,abs(float(edge)-expected_edge))
            elif known: raise ValueError('Out-of-range edge boundary accepted')
        examples.append({'samples':samples,'frames':len(result['positions']),'known_phone_frames':int(np.count_nonzero(result['phones']>=0)),
                         'known_edge_frames':int(np.count_nonzero(result['edge_known']))})
    if maximum>1e-7 or examples[0]['frames']!=0: raise ValueError('Independent MODEL target contract failed')
    return {'passed':True,'examples':examples,'maximum_edge_target_error':maximum,
            'checks':['global native frame grid','teacher30ms phones','15ms uncertain edges','SPN ignore','initial no ready frames']}


if __name__=='__main__': print(json.dumps(verify_targets()))
