"""Mirror the extension worklet's clipping/PCM16 conversion after resampling."""
import numpy as np


def render_pcm16(pcm):
    values=np.asarray(pcm,dtype=np.float32)
    if values.ndim!=1 or not np.isfinite(values).all(): raise ValueError('Finite mono capture required')
    clipped=np.clip(values.astype(np.float64),-1.,1.)
    # JavaScript Math.round goes toward+infinity on ties; NumPy.rint differs.
    scaled=clipped*np.where(clipped<0,32768.,32767.)
    return np.floor(scaled+.5).astype(np.int16).astype(np.float32)/32768
