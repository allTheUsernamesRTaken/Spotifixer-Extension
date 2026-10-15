"""Fetch two full-song Jamendo benchmark mixes with existing word/line references."""

import hashlib
import json
from pathlib import Path
import subprocess
import urllib.parse
import urllib.request

from align import configure_ffmpeg

SAMPLES = ("Avercage_-_Embers", "Rxbyn_-_Bad_Side")
BASE = "https://huggingface.co/datasets/jamendolyrics/jamendolyrics/resolve/main/"


def main():
    root = Path(__file__).resolve().parent / "input/jamendo"
    root.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(BASE + "subsets/en/metadata.jsonl", timeout=60) as response:
        metadata = [json.loads(line) for line in response.read().decode().splitlines()]
    sources = {"dataset": "JamendoLyrics MultiLang", "record": "https://huggingface.co/datasets/jamendolyrics/jamendolyrics",
               "license": "per-song Creative Commons; see each sample", "samples": []}
    for number, name in enumerate(SAMPLES, 1):
        row = next(item for item in metadata if item["name"] == name)
        sample_id = f"jam{number:02d}"
        directory = root / sample_id
        directory.mkdir(exist_ok=True)
        audio_url = BASE + "subsets/en/" + urllib.parse.quote(row["file_name"], safe="/")
        mp3 = directory / "audio.mp3"
        if not mp3.exists():
            urllib.request.urlretrieve(audio_url, mp3)
        subprocess.run([configure_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(mp3),
                        "-ac", "1", "-ar", "44100", str(directory / "audio.wav")], check=True)
        lyrics = "\n".join(line["text"] for line in row["lines"])
        (directory / "lyrics.txt").write_text(lyrics, encoding="utf-8")
        (directory / "reference.json").write_text(json.dumps(row["lines"], indent=2), encoding="utf-8")
        (directory / "reference_words.json").write_text(json.dumps(row["words"], indent=2), encoding="utf-8")
        (directory / "metadata.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
        with mp3.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        sources["samples"].append({"id": sample_id, "songname": f"{row['artist']} - {row['title']}",
                                  "license": row["license_type"], "source": row["url"], "audio_url": audio_url,
                                  "name": name, "mp3_sha256": digest})
        print(f"{sample_id}: {row['title']}, {len(row['lines'])} lines, {len(row['words'])} words", flush=True)
    (root / "sources.json").write_text(json.dumps(sources, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
