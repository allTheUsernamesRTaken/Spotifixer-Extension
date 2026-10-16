"""Bounded received-PCM frontend. No path, timestamps or future input API."""
import hashlib
from pathlib import Path
from time import perf_counter
import numpy as np


class ReceivedVocalBuffer:
    def __init__(self, estimate, window_samples=7*16000):
        if type(window_samples) is not int or window_samples < 16000:
            raise ValueError('Invalid received audio window')
        self.estimate = estimate
        self.limit = window_samples
        self.buffer = np.empty(0, dtype=np.float32)
        self.received_samples = 0

    def push(self, pcm):
        pcm = np.asarray(pcm, dtype=np.float32)
        if pcm.ndim != 1 or not 0 < len(pcm) <= 16000 or not np.isfinite(pcm).all():
            raise ValueError('Expected one finite received PCM packet up to one second')
        self.buffer = np.concatenate((self.buffer, pcm))[-self.limit:]
        estimated = np.asarray(self.estimate(self.buffer.copy()), dtype=np.float32)
        if estimated.shape != self.buffer.shape or not np.isfinite(estimated).all():
            raise ValueError('Separator changed the received audio grid')
        self.received_samples += len(pcm)
        # Re-estimation of old samples is internal context only; never emit them
        # twice or replace a packet with a future-context estimate.
        return estimated[-len(pcm):].copy()


class DemucsVocals(ReceivedVocalBuffer):
    def __init__(self):
        import torch
        from demucs.pretrained import get_model
        from demucs.apply import apply_model
        from torchaudio.functional import resample
        root = Path(__file__).resolve().parents[2]
        directory = root / 'experiments/lyrics-alignment/.models/torchhub'
        self.checkpoint = directory / 'checkpoints/955717e8-8726e21a.th'
        if not self.checkpoint.is_file():
            raise FileNotFoundError('Existing Demucs checkpoint missing; automatic downloads forbidden')
        torch.set_num_threads(4)
        torch.manual_seed(0)
        torch.hub.set_dir(str(directory))
        started = perf_counter()
        self.model = get_model('htdemucs').cuda().eval()
        vocal_index = self.model.sources.index('vocals')

        def estimate(pcm):
            tensor = torch.from_numpy(pcm).cuda()[None]
            stereo = resample(tensor, 16000, 44100).repeat(2, 1)
            mean, scale = stereo.mean(), stereo.std().clamp_min(1e-6)
            with torch.inference_mode():
                stems = apply_model(self.model, ((stereo-mean)/scale)[None], device='cuda',
                                    shifts=0, split=False, progress=False, num_workers=0)[0]
                result = resample((stems[vocal_index]*scale+mean).mean(0)[None], 44100, 16000)[0, :len(pcm)]
            values = result.cpu().numpy()
            torch.cuda.synchronize()
            return values

        estimate(np.zeros(16000, dtype=np.float32))
        self.load_warmup_seconds = perf_counter()-started
        self.metadata = {'model': 'htdemucs', 'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0),
                         'checkpoint_sha256': hashlib.sha256(self.checkpoint.read_bytes()).hexdigest(),
                         'window_seconds': 7, 'shifts': 0, 'split': False,
                         'load_warmup_seconds': self.load_warmup_seconds}
        torch.cuda.reset_peak_memory_stats()
        super().__init__(estimate)

    def resources(self):
        import torch
        return {'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated(),
                'peak_gpu_reserved_bytes': torch.cuda.max_memory_reserved()}
