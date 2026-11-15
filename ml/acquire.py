"""Slow, resumable original-video acquisition into one train/dev manifest.

No cookies, login, replacement recordings or DRM handling. Existing WAV downloads
are migrated losslessly; source downloads are removed after verified conversion.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import soundfile as sf

from .archive import load_training_annotation
from .common import load_config, write_json
from .data import intervals


def summary(manifest):
    out = {}
    for split in ("train", "dev"):
        rows = [s for s in manifest["songs"] if s["split"] == split]
        obtained = [s for s in rows if s.get("audio")]
        ready = [s for s in rows if s["status"] == "ready"]
        out[split] = {"candidates": len(rows), "statuses": dict(Counter(s["status"] for s in rows)),
                      "obtained_songs": len(obtained),
                      "obtained_hours": sum(s["samples"] for s in obtained) / 16000 / 3600,
                      "usable_songs": len(ready), "lines": sum(len(s["lines"]) for s in ready)}
    return out


def initialize(config):
    partition = json.loads(Path(config["partition"]).read_text(encoding="utf-8-sig"))
    # Only train/dev records enter this manifest; test references are never loaded.
    records = [r for r in partition["records"] if r["split"] in ("train", "dev")]
    lookup = {r["id"]: r for r in records}
    order = []
    for split in ("dev", "train"):
        order += partition["selected"][split] + partition["selected"][split + "_reserves"]
    if set(order) != set(lookup):
        raise ValueError("Partition ordering does not cover all train/dev candidates")
    path = Path(config["manifest"])
    old = json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {"songs": []}
    old_rows = {s["id"]: s for s in old["songs"]}
    if set(old_rows) - set(lookup):
        raise ValueError("Existing manifest contains unexpected candidates")
    songs = []
    for identity in order:
        candidate = lookup[identity]
        if identity in old_rows:
            row = old_rows[identity]
            if row["split"] != candidate["split"] or row["youtube_id"] != candidate["youtube_id"]:
                raise ValueError("Candidate split/source changed")
        else:
            row = {k: candidate[k] for k in ("id", "split", "artist", "title", "artist_group", "youtube_id")}
            row.update(status="pending", attempts=0)
        songs.append(row)
    return {"schema": 1, "source": "DALI original referenced YouTube recordings",
            "timing": "Supplied DALI line times; no timing repair or phone targets",
            "songs": songs}, lookup


def convert(source, target, ffmpeg):
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name("audio.tmp.flac")
    if temp.exists():
        temp.unlink()
    subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-i", str(source), "-map", "0:a:0",
                    "-ac", "1", "-ar", "16000", "-c:a", "flac", "-sample_fmt", "s16", "-n", str(temp)],
                   check=True, timeout=120, capture_output=True)
    info = sf.info(temp)
    if (info.samplerate, info.channels, info.subtype) != (16000, 1, "PCM_16") or not info.frames:
        raise ValueError("Converted audio format is invalid")
    if source.suffix == ".wav":
        before, rate = sf.read(source, dtype="int16")
        after, _ = sf.read(temp, dtype="int16")
        if rate != 16000 or not np.array_equal(before, after):
            raise ValueError("Legacy WAV-to-FLAC conversion changed PCM")
    temp.replace(target)
    return info.frames


def remove_sources(folder, root):
    folder = folder.resolve()
    if not folder.is_relative_to(root.resolve()):
        raise ValueError("Refuse cleanup outside audio root")
    for source in folder.glob("source.*"):
        if source.suffix.lower() in (".webm", ".m4a", ".mp4", ".mp3", ".ogg", ".opus"):
            source.unlink()
    wav = folder / "audio.wav"
    if wav.exists():
        wav.unlink()


def prepare(row, candidate, config, allowed):
    root = Path(config["audio_root"]).resolve()
    folder = root / row["id"]
    flac, wav = folder / "audio.flac", folder / "audio.wav"
    if not flac.exists():
        if not wav.exists():
            return False
        samples = convert(wav, flac, config["ffmpeg"])
    else:
        info = sf.info(flac)
        if (info.samplerate, info.channels, info.subtype) != (16000, 1, "PCM_16"):
            raise ValueError("Existing FLAC format changed")
        samples = info.frames
    row.update(audio=flac.relative_to(root).as_posix(), samples=samples, duration_seconds=samples/16000)
    annotation = load_training_annotation(config["archive"], row["id"],
                    allowed_ids=allowed[row["split"]], split=row["split"])
    try:
        lines, failures = intervals(annotation.annotations, samples / 16000)
        if not lines:
            raise ValueError("no_eligible_lines")
        row.update(status="ready", lines=lines, line_rejections=failures)
        row.pop("error", None)
    except ValueError as error:
        row.update(status="rejected", error=str(error), lines=[])
    remove_sources(folder, root)
    return True


def download(row, config):
    import yt_dlp
    folder = Path(config["audio_root"]) / row["id"]
    folder.mkdir(parents=True, exist_ok=True)
    options = dict(format="bestaudio/best", outtmpl=str(folder / "source.%(ext)s"),
                   noplaylist=True, quiet=True, no_warnings=True, socket_timeout=20,
                   retries=1, fragment_retries=1, max_filesize=64*1024**2,
                   js_runtimes={"node": {}}, cachedir=False, overwrites=False)
    url = "https://www.youtube.com/watch?v=" + row["youtube_id"]
    with yt_dlp.YoutubeDL(options) as downloader:
        info = downloader.extract_info(url, download=False)
        if info["id"] != row["youtube_id"] or info.get("is_live") or info.get("has_drm"):
            raise ValueError("Source mismatch/live/DRM candidate")
        if not 30 <= (info.get("duration") or 0) <= 900:
            raise ValueError("Source duration outside 30–900 seconds")
        row["source"] = {k: info.get(k) for k in ("id", "title", "channel", "duration", "license", "upload_date")}
        downloader.download([url])
    sources = [p for p in folder.glob("source.*") if p.suffix in (".webm", ".m4a", ".mp4", ".mp3", ".ogg", ".opus")]
    if len(sources) != 1:
        raise ValueError("Expected one original source audio file")
    convert(sources[0], folder / "audio.flac", config["ffmpeg"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="ml/configs/data.yaml")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    manifest, lookup = initialize(config)
    allowed = {s: {r["id"] for r in manifest["songs"] if r["split"] == s} for s in ("train", "dev")}
    def save():
        manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
        manifest["summary"] = summary(manifest)
        write_json(config["manifest"], manifest)
    # Adopt finished legacy work before issuing another network request.
    changed = 0
    for row in manifest["songs"]:
        if row["status"] != "pending":
            continue
        receipt = Path(config["audio_root"]) / row["id"] / "receipt.json"
        legacy = json.loads(receipt.read_text(encoding="utf-8-sig")) if receipt.exists() else None
        if legacy and legacy.get("youtube_id") != row["youtube_id"]:
            raise ValueError("Legacy source ID changed")
        if legacy and legacy["status"] != "prepared":
            row.update(status="unavailable", attempts=1, error=legacy.get("error", "Legacy unavailable/rejected"))
            changed += 1
        else:
            changed += int(prepare(row, lookup[row["id"]], config, allowed))
        if changed >= 25:
            save()
            changed = 0
    save()
    print(json.dumps(manifest["summary"]), flush=True)
    if args.prepare_only:
        return
    failures = 0
    for row in manifest["songs"]:
        if row["status"] not in ("pending", "retry"):
            continue
        if shutil.disk_usage(Path(config["audio_root"]).resolve()).free < config["min_free_gib"] * 1024**3:
            raise OSError("Acquisition stopped to preserve local free-space limit")
        row["attempts"] += 1
        start = time.monotonic()
        try:
            download(row, config)
            prepare(row, lookup[row["id"]], config, allowed)
            failures = 0
        except Exception as error:
            message = str(error)
            limited = any(t in message.lower() for t in ("429", "too many requests", "confirm you’re not a bot", "confirm you're not a bot"))
            row.update(status="retry" if limited else "unavailable", error=message[:1000])
            failures = failures + 1 if limited else 0
        save()
        print(json.dumps({k: row[k] for k in ("id", "split", "status", "attempts")}), flush=True)
        # Back off rather than repeatedly marking throttled videos unavailable.
        delay = max(config["seconds_between"] - (time.monotonic()-start), 0)
        if row["status"] == "retry":
            delay = max(delay, min(3600, 300 * 2**min(failures, 4)))
        time.sleep(delay)
    save()
    print(json.dumps(manifest["summary"]), flush=True)


if __name__ == "__main__":
    main()
