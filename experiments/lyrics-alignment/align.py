"""Align a local recording to supplied lyrics with the pretrained stable-ts baseline."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
from time import perf_counter


def configure_ffmpeg():
    """Use system FFmpeg, or the wheel's binary without changing the user's PATH."""
    existing = shutil.which("ffmpeg")
    if existing:
        return existing
    import imageio_ffmpeg

    directory = Path(__file__).parent / ".tools" / "ffmpeg"
    directory.mkdir(parents=True, exist_ok=True)
    executable = directory / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    if not executable.exists():
        shutil.copy2(imageio_ffmpeg.get_ffmpeg_exe(), executable)
    os.environ["PATH"] = str(directory.resolve()) + os.pathsep + os.environ.get("PATH", "")
    return str(executable.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--lyrics", type=Path, required=True)
    parser.add_argument("--language", default="en")
    parser.add_argument("--model", default="base")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()

    for path in (args.audio, args.lyrics):
        if not path.is_file():
            parser.error(f"Local input file not found: {path}")
    text = args.lyrics.read_text(encoding="utf-8-sig").strip()
    if not text:
        parser.error("The lyrics file is empty.")
    try:
        ffmpeg = configure_ffmpeg()
        import stable_whisper
        import torch
    except ImportError as error:
        parser.error(f"Cannot load stable-ts; install requirements.txt in the experiment environment. {error}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device != "auto":
        device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this environment. Use --device cpu or install a CUDA build of PyTorch.")

    started = perf_counter()
    model = stable_whisper.load_model(
        args.model, device=device, download_root=str(Path(__file__).parent / ".models"),
    )
    loaded = perf_counter()
    result = model.align(
        str(args.audio.resolve()), text, language=args.language, original_split=True,
    )
    aligned = perf_counter()
    if result is None or not result.segments:
        parser.error("Alignment returned no segments. Check the recording, lyrics, and language.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    result.save_as_json(str(args.output_dir / "alignment.json"))
    result.to_srt_vtt(str(args.output_dir / "alignment.srt"), word_level=False)
    summary = {
        "stable_ts_version": importlib.metadata.version("stable-ts"),
        "model": args.model,
        "device": device,
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "ffmpeg": ffmpeg,
        "language": args.language,
        "audio": str(args.audio.resolve()),
        "lyrics": str(args.lyrics.resolve()),
        "model_load_seconds": round(loaded - started, 3),
        "alignment_seconds": round(aligned - loaded, 3),
        "segments": len(result.segments),
    }
    (args.output_dir / "run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Outputs: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
