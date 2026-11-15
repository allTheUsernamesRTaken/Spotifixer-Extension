"""Batched Emformer CTC with the official LibriSpeech signal normalization."""
import json
from pathlib import Path

import torch
from torch import nn

from .data import LABELS, HOP, SEGMENT, RIGHT


class SpeechFeatures(nn.Module):
    def __init__(self, statistics):
        super().__init__()
        import torchaudio
        self.register_buffer("window", torch.hann_window(400))
        self.register_buffer("mel_bank", torchaudio.functional.melscale_fbanks(201, 0, 8000, 80, 16000))
        self.register_buffer("mean", torch.tensor(statistics["mean"]))
        self.register_buffer("invstddev", torch.tensor(statistics["invstddev"]))

    def chunk(self, pcm, tail=None, started=False):
        values = pcm if tail is None else torch.cat((tail, pcm), dim=-1)
        if not started:
            if values.shape[-1] <= 200:
                return pcm.new_empty(pcm.shape[0], 0, 80), values.clone(), False
            values = torch.nn.functional.pad(values[:, None], (200, 0), mode="reflect")[:, 0]
            started = True
        count = max(0, (values.shape[-1] - 400) // HOP + 1)
        if count:
            frames = values.unfold(-1, 400, HOP)
            power = torch.fft.rfft(frames * self.window).abs().square()
            energy = (power @ self.mel_bank) * (32767. ** 2)
            features = torch.where(energy > torch.e, energy.clamp_min(torch.e).log(), energy / torch.e)
            features = (features - self.mean) * self.invstddev
        else:
            features = pcm.new_empty(pcm.shape[0], 0, 80)
        return features, values[..., count*HOP:].clone(), started

    def forward(self, pcm):
        # FFT/log normalization remains float32 even when the encoder uses AMP.
        with torch.autocast(device_type=pcm.device.type, enabled=False):
            return self.chunk(pcm.float())[0]


class AcousticModel(nn.Module):
    def __init__(self, config, seed=14):
        super().__init__()
        import torchaudio
        torch.manual_seed(seed)
        base = torchaudio.models.emformer_rnnt_base(num_symbols=4097)
        self.encoder = base.transcriber
        del base
        assets = Path(config["assets"])
        if config["initialization"] == "pretrained":
            state = torch.load(assets / "emformer_rnnt_base_librispeech.pt", map_location="cpu", weights_only=True)
            self.encoder.load_state_dict({k.removeprefix("transcriber."): v for k, v in state.items()
                                          if k.startswith("transcriber.")})
        elif config["initialization"] != "scratch":
            raise ValueError("initialization must be pretrained or scratch")
        self.features = SpeechFeatures(json.loads((assets / "global_stats_rnnt_librispeech.json").read_text()))
        for module in self.encoder.modules():
            if isinstance(module, nn.Dropout):
                module.p = config.get("dropout", .1)
            if hasattr(module, "dropout") and isinstance(module.dropout, (int, float)):
                module.dropout = config.get("dropout", .1)
        torch.manual_seed(seed + 100)
        self.ctc = nn.Linear(1024, len(LABELS))
        self.augment = config.get("specaugment", {})

    def forward(self, pcm, main_frames):
        features = self.features(pcm)
        main = int(main_frames.max())
        if features.shape[1] < main + RIGHT:
            raise ValueError("Missing actual right context")
        features = features[:, :main+RIGHT]
        if self.training and self.augment.get("enabled", False):
            features = self.specaugment(features, main_frames)
        # lengths counts utterance frames, excluding appended right context.
        encoded, _ = self.encoder(features, main_frames.to(pcm.device))
        return self.ctc(encoded)

    def specaugment(self, features, lengths):
        features = features.clone()
        for i, length in enumerate(lengths.tolist()):
            for _ in range(self.augment.get("time_masks", 2)):
                width = int(torch.randint(0, min(self.augment.get("time_width", 40), length // 5)+1, ()).item())
                start = int(torch.randint(0, length-width+1, ()).item())
                features[i, start:start+width] = 0
            for _ in range(self.augment.get("frequency_masks", 2)):
                width = int(torch.randint(0, self.augment.get("frequency_width", 12)+1, ()).item())
                start = int(torch.randint(0, 80-width+1, ()).item())
                features[i, :length, start:start+width] = 0
        return features

    def encode_block(self, features, state=None):
        if features.shape[1:] != (SEGMENT + RIGHT, 80):
            raise ValueError("Expected one segment with actual right context")
        output, _, state = self.encoder.infer(features, torch.full(
            (features.shape[0],), SEGMENT, device=features.device, dtype=torch.long), state)
        return self.ctc(output), state


def line_logits(logits, batch):
    first, lengths = batch["first"].to(logits.device), batch["lengths"].to(logits.device)
    offsets = torch.arange(int(lengths.max()), device=logits.device)
    indices = (first[:, None] + offsets).clamp_max(logits.shape[1]-1)
    return logits.gather(1, indices[..., None].expand(-1, -1, logits.shape[-1]))


def ctc_losses(logits, batch):
    with torch.autocast(device_type=logits.device.type, enabled=False), torch.backends.cudnn.flags(enabled=False):
        log_probs = logits.float().log_softmax(-1).transpose(0, 1)
        losses = torch.nn.functional.ctc_loss(log_probs, batch["targets"].to(logits.device),
                    batch["lengths"], batch["target_lengths"], reduction="none", zero_infinity=False)
        losses = losses / batch["target_lengths"].to(logits.device)
    if not torch.isfinite(losses).all():
        raise ValueError("Nonfinite CTC: check target/frame feasibility and numerical stability")
    return losses
