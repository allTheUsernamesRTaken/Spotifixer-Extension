"""Pinned local-only acoustic backends. No reference or network dependencies."""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


class AcousticModel:
    def __init__(self, name, device="cuda", separate=False, checkpoint_dir=None):
        import torch
        torch.set_num_threads(4)
        self.device, self.name = device, name
        self.normalize = name in ("singing","adapted")
        self.order = None
        self.separator = None
        if separate:
            from demucs.pretrained import get_model
            torch.hub.set_dir(str(HERE.parent / "lyrics-alignment/.models/torchhub"))
            weight = Path(torch.hub.get_dir()) / "checkpoints/955717e8-8726e21a.th"
            if not weight.is_file():
                raise FileNotFoundError("Existing Demucs checkpoint missing")
            self.separator = get_model("htdemucs").to(device).eval()
        if name in ("singing","adapted"):
            from transformers import Wav2Vec2ForCTC
            if name == "adapted" and checkpoint_dir is None:
                raise ValueError("An explicit local adapted checkpoint directory is required")
            directory = Path(checkpoint_dir) if checkpoint_dir else HERE / ".models/singing"
            self.checkpoint = directory / ("model.safetensors" if (directory/"model.safetensors").exists() else "pytorch_model.bin")
            self.model = Wav2Vec2ForCTC.from_pretrained(directory, local_files_only=True, weights_only=True).to(device).eval()
            vocab = json.loads((directory / "vocab.json").read_text())
            labels = [f"<unused-{i}>" for i in range(self.model.config.vocab_size)]
            for label, index in vocab.items():
                labels[index] = label.upper()
            blank = self.model.config.pad_token_id
            if vocab.get("[PAD]") != blank:
                raise ValueError("Vocabulary/CTC blank mismatch")
            self.order = [blank] + [i for i in range(len(labels)) if i != blank]
            self.labels = [labels[i] for i in self.order]
        else:
            import torchaudio
            torch.hub.set_dir(str(HERE.parent / "lyrics-alignment/.models/torchhub"))
            mms = name == "mms"
            bundle = torchaudio.pipelines.MMS_FA if mms else torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
            self.checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / Path(bundle._path).name
            if not self.checkpoint.is_file():
                raise FileNotFoundError(f"No automatic download: {self.checkpoint}")
            self.model = (bundle.get_model(with_star=False) if mms else bundle.get_model()).to(device).eval()
            self.labels = list(bundle.get_labels(star=None) if mms else bundle.get_labels())

    def infer(self, pcm):
        import torch
        tensor = torch.from_numpy(np.asarray(pcm, dtype=np.float32).copy()).unsqueeze(0).to(self.device)
        if self.separator is not None:
            from demucs.apply import apply_model
            from torchaudio.functional import resample
            # A rolling received window only; no full-recording stem is read.
            stereo = resample(tensor, 16000, 44100).repeat(2, 1)
            mean, std = stereo.mean(), stereo.std().clamp_min(1e-6)
            with torch.inference_mode():
                stems = apply_model(self.separator, ((stereo - mean) / std)[None],
                                    device=self.device, shifts=0, split=True, overlap=.25,
                                    progress=False, num_workers=0)[0]
                tensor = resample((stems[self.separator.sources.index("vocals")] * std + mean).mean(0)[None], 44100, 16000)
                tensor = tensor[:, :len(pcm)]
        if self.normalize:
            tensor = (tensor - tensor.mean()) / torch.sqrt(tensor.var(unbiased=False) + 1e-7)
        with torch.inference_mode():
            if self.name in ("singing","adapted"):
                logits = self.model(tensor).logits[..., self.order]
            else:
                logits, _ = self.model(tensor)
            return logits[0].log_softmax(-1).cpu().numpy()
