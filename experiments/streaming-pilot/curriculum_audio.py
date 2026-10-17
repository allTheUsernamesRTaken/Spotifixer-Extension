"""Training-only accompaniment attenuation from exact original studio stems.

No teacher, separation network or inferred transcript. Same scalar gain applies
to a section and its causal prefix. Full-mixture validation/inference unchanged.
"""
from functools import lru_cache
import math
import wave
import numpy as np
from data import sha256


def background_gain(step,microbatch_index,ramp_updates=1500):
    if step<0 or microbatch_index not in range(4) or ramp_updates<1:
        raise ValueError('Expected nonnegative update and four-way microbatch')
    progress=min(1.,step/ramp_updates)
    return progress+(1-progress)*(0.,.25,.5,1.)[microbatch_index]


def interpolate(mixture,vocals,gain):
    if (not math.isfinite(gain) or not 0<=gain<=1 or mixture.shape!=vocals.shape
            or mixture.dtype!=np.float32 or vocals.dtype!=np.float32
            or not np.isfinite(mixture).all() or not np.isfinite(vocals).all()
            or np.max(np.abs(mixture),initial=0)>1 or np.max(np.abs(vocals),initial=0)>1):
        raise ValueError('Expected equally timed normalized original PCM and bounded background gain')
    if gain==1:return mixture.copy()
    if gain==0:return vocals.copy()
    return ((1-gain)*vocals+gain*mixture).astype(np.float32)


class StudioAudio:
    def __init__(self,corpus):self.corpus=corpus

    @lru_cache(maxsize=128)
    def vocals(self,identity):
        song=self.corpus.songs[identity];path=song['audio'].with_name('original-vocals.wav')
        if sha256(path)!=song['row']['hashes']['original-vocals.wav']:
            raise ValueError('Original studio vocal source changed')
        with wave.open(str(path)) as handle:
            if (handle.getframerate(),handle.getnchannels(),handle.getsampwidth())!=(16000,1,2):
                raise ValueError('Expected exact16kHz mono PCM16 studio source')
            values=np.frombuffer(handle.readframes(handle.getnframes()),dtype='<i2').astype(np.float32)/32768
        if values.shape!=self.corpus.audio(identity).shape:raise ValueError('Studio/mixture clocks differ')
        return values

    def interval(self,identity,left,right,gain):
        if left<0 or right<=left:raise ValueError('Invalid section or priming interval')
        full=self.corpus.audio(identity)
        if right>len(full):raise ValueError('Truncated mixture')
        if gain==1:return full[left:right].copy()  # Does not read a vocal inference input.
        return interpolate(full[left:right],self.vocals(identity)[left:right],gain)
