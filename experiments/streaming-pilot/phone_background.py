"""Training-only instrumental overlay with unchanged original human phone times."""
from functools import lru_cache
import json
from pathlib import Path
import wave
import numpy as np
from data import sha256


def overlay(pcm,prefix,background,phase,snr_db):
    if (pcm.ndim!=1 or prefix.ndim!=1 or background.ndim!=1 or not len(pcm) or not len(background)
            or not all(np.isfinite(x).all() and np.max(np.abs(x),initial=0)<=1.001 for x in (pcm,prefix,background))
            or not -10<=snr_db<=20 or not isinstance(phase,int) or not 0<=phase<len(background)):
        raise ValueError('Invalid normalized training overlay')
    joined=np.r_[prefix,pcm].astype(np.float32)
    bed=background[(np.arange(len(joined))+phase)%len(background)]
    reference=max(.015,float(np.sqrt(np.mean(pcm.astype(np.float64)**2))))
    bed_rms=float(np.sqrt(np.mean(bed[len(prefix):].astype(np.float64)**2)))
    if bed_rms<1e-6:raise ValueError('Silent background is not the intended augmentation')
    gain=reference*10**(-snr_db/20)/bed_rms
    mixed=joined+bed*gain;normalizer=max(1.,float(np.max(np.abs(mixed)))/.99)
    mixed=(mixed/normalizer).astype(np.float32)
    return mixed[len(prefix):].copy(),mixed[:len(prefix)].copy(),{
        'requested_db_relative_to_crop_rms_floor':snr_db,'clean_rms_reference':reference,'background_gain':gain,
        'shared_peak_normalizer':normalizer,'background_phase':phase,
        'limits':'training-only scalar based on target crop RMS floor.015; not measured isolated-vocal SNR.4s background loops, no inference normalization.'}


class Backgrounds:
    def __init__(self,root,split='train'):
        self.root=Path(root).resolve();self.manifest=json.loads((self.root/'manifest.json').read_text())
        if self.manifest['status']!='complete' or self.manifest.get('split')!=split or self.manifest.get('test_backgrounds') is not False:
            raise ValueError('Require complete intended source split, never test backgrounds')
        self.hash=sha256(self.root/'manifest.json');self.clips=self.manifest['clips']
        if not self.clips or len({r['id'] for r in self.clips})!=len(self.clips):raise ValueError('Missing/duplicate background clips')
        for row in self.clips:
            path=(self.root/row['id']).resolve()
            if (not path.is_relative_to(self.root) or row['right_sample']-row['left_sample']!=64000
                    or row['left_sample']/16000<row['source_section_start']+.3-1e-8
                    or row['right_sample']/16000>row['source_section_end']-.3+1e-8
                    or row['max_original_vocal_frame_rms']>=row['vocal_rejection_threshold']
                    or sha256(path)!=row['sha256']):raise ValueError('Background source identity/guard differs')
        # Overlay gain can amplify a very quiet crop. Also cap residual vocal
        # energy relative to the music, so a quiet absolute stem is insufficient.
        # Source clips remain preserved; filtering is independent of model scores.
        if any(not np.isfinite(row['mixture_rms']) or row['mixture_rms']<=0 for row in self.clips):raise ValueError('Invalid source music energy')
        self.excluded=[r['id'] for r in self.clips if r['max_original_vocal_frame_rms']>.02*r['mixture_rms']]
        self.clips=[r for r in self.clips if r['id'] not in self.excluded]
        if not self.clips:raise ValueError('No sufficiently clean instrumental sources')

    @lru_cache(maxsize=512)
    def audio(self,index):
        with wave.open(str(self.root/self.clips[index]['id'])) as handle:
            if (handle.getframerate(),handle.getnchannels(),handle.getsampwidth(),handle.getnframes())!=(16000,1,2,64000):
                raise ValueError('Unexpected4second background clock/PCM')
            return np.frombuffer(handle.readframes(64000),dtype='<i2').astype(np.float32)/32768

    def mix(self,pcm,prefix,rng,snr_db):
        if snr_db is None:return pcm.copy(),prefix.copy(),{'clean_control':True}
        index=rng.randrange(len(self.clips));background=self.audio(index);phase=rng.randrange(len(background))
        target,context,receipt=overlay(pcm,prefix,background,phase,snr_db)
        return target,context,{**receipt,'background_id':self.clips[index]['id']}


class AugmentedCorpus:
    def __init__(self,corpus,backgrounds,rng):self.corpus=corpus;self.backgrounds=backgrounds;self.rng=rng;self.snr_db=None
    def example(self,*args,**kwargs):
        pcm,prefix,target,record=self.corpus.example(*args,**kwargs)
        pcm,prefix,_=self.backgrounds.mix(pcm,prefix,self.rng,self.snr_db)
        return pcm,prefix,target,record
