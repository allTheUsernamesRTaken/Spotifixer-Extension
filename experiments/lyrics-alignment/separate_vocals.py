"""Separate full Jamendo mixes with htdemucs, preserving the evaluation timeline."""

import json
from pathlib import Path
import random
import shutil
from time import perf_counter

from align import configure_ffmpeg


def main():
    import soundfile as sf
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    from demucs.separate import load_track

    configure_ffmpeg()
    root = Path(__file__).resolve().parent
    source = root / "input/jamendo"
    destination = root / "input/jamendo-vocals"
    destination.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(root / ".models/torchhub"))
    started = perf_counter()
    model = get_model("htdemucs").eval()
    loaded = perf_counter() - started
    for sample in ("jam01", "jam02"):
        random.seed(0)
        torch.manual_seed(0)
        out = destination / sample
        out.mkdir(exist_ok=True)
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        wav = load_track(source / sample / "audio.mp3", model.audio_channels, model.samplerate)
        reference = wav.mean(0)
        mean, std = reference.mean(), reference.std()
        wav = (wav - mean) / std
        with torch.inference_mode():
            stems = apply_model(model, wav[None], device="cuda", shifts=1, split=True,
                                overlap=0.25, progress=True, num_workers=0)[0]
        vocals = (stems[model.sources.index("vocals")] * std + mean).mean(0).cpu().numpy()
        torch.cuda.synchronize()
        elapsed = perf_counter() - started
        # PCM16 keeps compatibility with every runner, including Python 2 Kaldi.
        peak = abs(vocals).max()
        if peak > 0.99:
            vocals *= 0.99 / peak
        sf.write(out / "audio.wav", vocals, model.samplerate, subtype="PCM_16")
        for name in ("lyrics.txt", "reference.json", "reference_words.json", "metadata.json"):
            shutil.copyfile(source / sample / name, out / name)
        run = {"model": "htdemucs", "device": "cuda", "seed": 0, "shifts": 1, "overlap": 0.25,
               "model_load_seconds": round(loaded, 3), "separation_seconds": round(elapsed, 3),
               "peak_cuda_allocated_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
               "samples": len(vocals), "sample_rate": model.samplerate,
               "input": "original stereo MP3; separated vocal averaged to mono; no temporal trimming"}
        (out / "separation.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
        print(json.dumps({"sample": sample, **run}), flush=True)
    shutil.copyfile(source / "sources.json", destination / "sources.json")


if __name__ == "__main__":
    main()
