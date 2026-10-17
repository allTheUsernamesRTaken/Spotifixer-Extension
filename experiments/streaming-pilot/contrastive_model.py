"""Fresh causal audio/text embeddings for a bounded direct-matching pilot.

Inspired by Durand et al. (2023), not a reproduction of their offline system.
No categorical phone head, CTC blank, learned duration model or outside weights.
Audio sees only received samples. Full supplied text may be encoded in advance.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from model import RECEPTIVE, STRIDE

PAD = 40                       # distinct from the old dense model's silence0
CONTEXT = 2


def contexts(phones):
    """Canonical pronunciation contexts, NOT human phone-time annotations."""
    phones = [int(p) for p in phones]
    if any(not 1 <= p < PAD for p in phones):
        raise ValueError('Text query requires supported nonsilence phones')
    padded = [PAD] * CONTEXT + phones + [PAD] * CONTEXT
    return [tuple(padded[i:i + 2 * CONTEXT + 1]) for i in range(len(phones))]


class FrameGroupNorm(nn.Module):
    """Group normalization over channels/frequency inside each single frame."""
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)

    def forward(self, x):
        batch, channels, frames, bins = x.shape
        if not frames:
            return x
        y = x.permute(0, 2, 1, 3).reshape(batch * frames, channels, bins)
        return self.norm(y).reshape(batch, frames, channels, bins).permute(0, 2, 1, 3)


class CausalSpectralBlock(nn.Module):
    def __init__(self, incoming, outgoing, dilation, frequency_stride):
        super().__init__()
        self.context = 2 * dilation
        self.conv = nn.Conv2d(incoming, outgoing, 3, stride=(1, frequency_stride),
                              dilation=(dilation, 1), padding=(0, 1))
        self.norm = FrameGroupNorm(outgoing)
        self.skip = nn.Conv2d(incoming, outgoing, 1, stride=(1, frequency_stride))

    def chunk(self, x, past=None):
        if past is None:
            past = x.new_zeros(x.shape[0], x.shape[1], self.context, x.shape[-1])
        joined = torch.cat((past, x), dim=2)
        future_state = joined[:, :, -self.context:].clone()
        return F.gelu(self.norm(self.conv(joined)) + self.skip(x)), future_state


class ContrastiveAligner(nn.Module):
    """Finite 1.225s past receptive field; no future audio or recurrent state."""
    audio_context_frames = 60

    def __init__(self, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.register_buffer('window', torch.hann_window(RECEPTIVE))
        edges = 700 * (10 ** torch.linspace(0, math.log10(1 + 8000 / 700), 82) - 1)
        frequencies = torch.linspace(0, 8000, 257)[:, None]
        bank = torch.minimum((frequencies - edges[:-2]) / (edges[1:-1] - edges[:-2]),
                             (edges[2:] - frequencies) / (edges[2:] - edges[1:-1])).clamp_min(0)
        self.register_buffer('mel_bank', bank * 2 / (edges[2:] - edges[:-2]))
        channels = (1, 32, 32, 64, 64, 96, 96, 128, 128)
        self.blocks = nn.ModuleList(CausalSpectralBlock(channels[i], channels[i + 1], d, s)
                                   for i, (d, s) in enumerate(zip((1, 1, 2, 2, 4, 4, 8, 8),
                                                                  (2, 1, 2, 1, 2, 1, 1, 1))))
        self.audio_projection = nn.Linear(128, 64)
        self.voice = nn.Linear(129, 1)
        self.symbol = nn.Embedding(PAD + 1, 32, padding_idx=PAD)
        self.text_projection = nn.Sequential(nn.Linear((2 * CONTEXT + 1) * 32, 128),
                                             nn.ReLU(), nn.Linear(128, 64))

    def encode_text(self, query):
        if query.ndim != 2 or query.shape[1] != 2 * CONTEXT + 1:
            raise ValueError('Expected one canonical context per text query')
        return F.normalize(self.text_projection(self.symbol(query).flatten(1)), dim=-1)

    def forward_chunk(self, pcm, state=None):
        if pcm.ndim != 2 or not pcm.shape[-1]:
            raise ValueError('Expected nonempty mono PCM batch')
        values = pcm if state is None else torch.cat((state['samples'], pcm), dim=-1)
        count = max(0, (values.shape[-1] - RECEPTIVE) // STRIDE + 1)
        next_state = {'samples': values[:, count * STRIDE:].clone(),
                      'blocks': None if state is None else state['blocks']}
        if not count:
            return pcm.new_empty(pcm.shape[0], 0, 64), pcm.new_empty(pcm.shape[0], 0), next_state
        frames = values.unfold(-1, RECEPTIVE, STRIDE)
        power = torch.fft.rfft(frames * self.window, n=512).abs().square() / self.window.square().sum()
        spectral = ((power @ self.mel_bank).clamp_min(1e-10).log() + 10) / 5
        energy = (frames.square().mean(-1, keepdim=True).clamp_min(1e-10).log() + 10) / 5
        x = spectral[:, None]
        tails = []
        for i, block in enumerate(self.blocks):
            x, past = block.chunk(x, None if next_state['blocks'] is None else next_state['blocks'][i])
            tails.append(past)
        hidden = x.mean(-1).transpose(1, 2)
        embeddings = F.normalize(self.audio_projection(hidden), dim=-1)
        voice = self.voice(torch.cat((hidden, energy), dim=-1)).squeeze(-1)
        next_state['blocks'] = tails
        return embeddings, voice, next_state

    def forward(self, pcm):
        audio, voice, _ = self.forward_chunk(pcm)
        return audio, voice


def section_contrastive(audio, positive, negative):
    """Unordered section presence loss; never invent an individual token time.

All input frames belong to the author's section. Positives maximize their best
match, negatives target zero cosine. A gap has no positives. Cosines are not
calibrated match probabilities. Weak section errors remain possible.
"""
    if audio.ndim != 2 or not len(audio) or not len(negative):
        raise ValueError('Expected audio frames and explicit mismatched queries')
    positive_scores = (audio @ positive.T).amax(0) if len(positive) else audio.new_empty(0)
    negative_scores = (audio @ negative.T).amax(0)
    loss = negative_scores.square().mean()
    if len(positive):
        loss = loss + (positive_scores - 1).square().mean()
    return loss, positive_scores, negative_scores
