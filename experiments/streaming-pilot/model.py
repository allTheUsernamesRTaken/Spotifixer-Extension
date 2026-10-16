"""Compact received-window acoustic model: wav2vec CNN + causal GRU + CTC.

The CNN's group normalization uses the supplied window. It is NOT frame-causal:
only a bounded already-received window may be passed, with recomputation rather
than carrying states across differently normalized windows. No external audio,
lyrics, times, duration or target position enters acoustic inference.
"""
from pathlib import Path
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LABELS = ['<blank>', "'"] + list('abcdefghijklmnopqrstuvwxyz') + ['|']
SAMPLE_RATE = 16000
STRIDE = 320
RECEPTIVE = 400
WINDOW = 8 * SAMPLE_RATE
PACKET = 3840  # 240 ms; same packet cadence in training/replay/browser.


def lengths(samples):
    """Exact valid-convolution output grid, not padded frames."""
    return torch.div(samples-RECEPTIVE, STRIDE, rounding_mode='floor')+1


class Acoustic(nn.Module):
    def __init__(self, initialization='scratch', seed=0):
        super().__init__()
        if initialization not in ('scratch', 'pretrained'):
            raise ValueError('Unknown initialization')
        import torchaudio
        torch.manual_seed(seed)
        bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
        if initialization == 'pretrained':
            directory = ROOT / 'experiments/lyrics-alignment/.models/torchhub'
            checkpoint = directory / 'checkpoints' / Path(bundle._path).name
            if not checkpoint.is_file():
                raise FileNotFoundError('No automatic download: cached speech checkpoint required')
            torch.hub.set_dir(str(directory))
            base = bundle.get_model()
        else:
            base = torchaudio.models.wav2vec2_base()
        self.features = base.feature_extractor
        del base
        # Identical head initialization across conditions, independent of whether
        # a pretrained base consumed random draws during construction/loading.
        torch.manual_seed(seed+100)
        self.projection = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 256), nn.GELU())
        self.recurrent = nn.GRU(256, 256, num_layers=3, batch_first=True, dropout=.1)
        self.ctc = nn.Linear(256, len(LABELS))
        self.voice = nn.Linear(256, 1)

    def forward(self, pcm):
        if pcm.ndim != 2 or pcm.shape[1] < RECEPTIVE or pcm.shape[1] > WINDOW:
            raise ValueError('Expected batch of 25 ms–8 s mono 16 kHz received PCM')
        # Window-local preprocessing is shared by fitting and inference. Padded
        # examples are not batched together: normalization must see exact PCM.
        mean = pcm.mean(-1, keepdim=True)
        normalized = (pcm-mean)/torch.sqrt(pcm.var(-1, unbiased=False, keepdim=True)+1e-7)
        features, _ = self.features(normalized, None)
        hidden, _ = self.recurrent(self.projection(features))
        return self.ctc(hidden), self.voice(hidden).squeeze(-1)


class ReceivedStream:
    """Accept exact received packets, emit each global acoustic frame once."""
    def __init__(self, model, device='cpu', right_context=.24):
        if right_context < 0 or right_context > .48:
            raise ValueError('Unsupported context')
        self.model, self.device = model.eval(), device
        self.context_samples = round(right_context*SAMPLE_RATE)
        self.reset()

    def reset(self):
        self.buffer = torch.empty(0, dtype=torch.float32)
        self.received = self.origin = self.last_frame = 0

    def accept(self, packet):
        packet = torch.as_tensor(packet, dtype=torch.float32).flatten().cpu()
        if len(packet) != PACKET or not torch.isfinite(packet).all() or packet.abs().max() > 1.001:
            raise ValueError('Expected finite 240 ms normalized received PCM')
        self.received += len(packet)
        self.buffer = torch.cat((self.buffer, packet))
        start = max(0, (self.received-WINDOW)//STRIDE*STRIDE)
        piece = self.buffer[start-self.origin:]
        with torch.inference_mode():
            logits, voice = self.model(piece[None].to(self.device))
            frame_ids = torch.arange(logits.shape[1], device=logits.device)+start//STRIDE
            # A frame spans [320*i,320*i+400). Wait for the entire receptive
            # field plus declared received right context before emitting it.
            ready = ((frame_ids*STRIDE+RECEPTIVE+self.context_samples) <= self.received) & (frame_ids >= self.last_frame)
            result = (logits[0, ready].log_softmax(-1).cpu(), voice[0, ready].sigmoid().cpu(),
                      (frame_ids[ready].cpu().double()*STRIDE+RECEPTIVE/2)/SAMPLE_RATE)
            if ready.any():
                self.last_frame = int(frame_ids[ready][-1])+1
        # Retain only the next bounded received window; never the full recording.
        retain = max(0, ((self.received+PACKET-WINDOW)//STRIDE)*STRIDE)
        self.buffer = self.buffer[retain-self.origin:]
        self.origin = retain
        return result
