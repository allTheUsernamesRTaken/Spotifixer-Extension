"""Prepare 16 kHz inputs to avoid pathological FFT sizes in legacy SciPy resampling."""

from pathlib import Path
import subprocess
from align import configure_ffmpeg

SAMPLES = (("en001a", "csd"), ("en007a", "csd"), ("en017a", "csd"),
           ("jam01", "jamendo"), ("jam02", "jamendo"))


def main():
    root = Path(__file__).resolve().parent
    destination = root / ".tools/autolyrix-input"
    destination.mkdir(parents=True, exist_ok=True)
    for sample, dataset in SAMPLES:
        lyrics = (root / f"input/{dataset}/{sample}/lyrics.txt").read_text(encoding="utf-8-sig")
        (destination / f"{sample}.txt").write_text(lyrics, encoding="utf-8", newline="\n")
        subprocess.run([configure_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-i",
                        str(root / f"input/{dataset}/{sample}/audio.wav"), "-ar", "16000", "-ac", "1",
                        str(destination / f"{sample}.wav")], check=True)


if __name__ == "__main__":
    main()
