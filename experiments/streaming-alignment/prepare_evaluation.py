"""Deterministic eight-song selection, pinned public dataset, bounded downloads.

Selection happens before evaluation inference. No model results are consulted.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import urllib.parse
import urllib.request

from recovery import HERE, atomic_json, sha256, utc_now

DATASET = "jamendolyrics/jamendolyrics"
DEVELOPMENT = {"Avercage_-_Embers", "Rxbyn_-_Bad_Side"}
LIMIT = 5 * 2**30


def get_bytes(url, maximum=50 * 2**20):
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read(maximum + 1)
    if len(data) > maximum:
        raise RuntimeError("Download limit exceeded")
    return data


def prepare():
    api = json.loads(get_bytes(f"https://huggingface.co/api/datasets/{DATASET}"))
    revision = api["sha"]
    base = f"https://huggingface.co/datasets/{DATASET}/resolve/{revision}/subsets/en/"
    metadata = get_bytes(base + "metadata.jsonl")
    rows = [json.loads(line) for line in metadata.decode().splitlines()]
    eligible = sorted((row for row in rows if row["language"] == "en" and row["name"] not in DEVELOPMENT),
                      key=lambda row: row["name"])
    if len(eligible) < 8:
        raise RuntimeError("Fewer than eight eligible English recordings")
    selected = eligible[:8]
    root = HERE / "input/evaluation"
    root.mkdir(parents=True, exist_ok=True)
    (root / "metadata.jsonl").write_bytes(metadata)
    selection = {"selected_at": utc_now(), "dataset": DATASET, "revision": revision,
                 "metadata_sha256": hashlib.sha256(metadata).hexdigest(),
                 "selection_rule": "first eight by metadata name, language en, excluding two development names; no result-based exclusions",
                 "pretraining_overlap": "unknown", "songs": []}
    for index, row in enumerate(selected, 1):
        selection["songs"].append({"id": f"eval{index:02d}", "name": row["name"],
                                   "artist": row["artist"], "title": row["title"],
                                   "license": row["license_type"], "source": row["url"],
                                   "audio_url": base + urllib.parse.quote(row["file_name"], safe="/")})
    atomic_json(HERE / "configs/evaluation-selection.json", selection)
    sys.path.insert(0, str(HERE.parent / "lyrics-alignment"))
    from align import configure_ffmpeg
    ffmpeg = configure_ffmpeg()
    downloaded, hashes = len(metadata), set()
    for song, row in zip(selection["songs"], selected):
        folder = root / song["id"]
        folder.mkdir(exist_ok=True)
        mp3 = folder / "audio.mp3"
        if not mp3.exists():
            data = get_bytes(song["audio_url"], maximum=min(200 * 2**20, LIMIT - downloaded))
            downloaded += len(data)
            if downloaded > LIMIT:
                raise RuntimeError("5 GiB download budget exceeded")
            temporary = mp3.with_suffix(".mp3.part")
            temporary.write_bytes(data)
            temporary.replace(mp3)
        digest = sha256(mp3)
        if digest in hashes:
            raise RuntimeError("Duplicate recording in evaluation selection")
        hashes.add(digest)
        dev_sources = json.loads((HERE.parent / "lyrics-alignment/input/jamendo/sources.json").read_text())
        if digest in {item["mp3_sha256"] for item in dev_sources["samples"]}:
            raise RuntimeError("Evaluation recording duplicates development audio")
        wav = folder / "audio.wav"
        if not wav.exists():
            subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(mp3),
                            "-ac", "1", "-ar", "44100", str(wav)], check=True, timeout=120)
        (folder / "lyrics.txt").write_text("\n".join(line["text"] for line in row["lines"]), encoding="utf-8")
        atomic_json(folder / "reference.json", row["lines"])
        atomic_json(folder / "metadata.json", row)
        song.update(mp3_sha256=digest, wav_sha256=sha256(wav), lyrics_sha256=sha256(folder / "lyrics.txt"),
                    reference_sha256=sha256(folder / "reference.json"))
        atomic_json(HERE / "configs/evaluation-selection.json", selection)
        print(json.dumps({"prepared": song["id"], "name": song["name"]}), flush=True)
    selection.update(downloaded_bytes_this_run=downloaded, completed_at=utc_now())
    atomic_json(HERE / "configs/evaluation-selection.json", selection)


if __name__ == "__main__":
    prepare()
