"""Replay cached causal acoustic updates, then separately evaluate references."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from acoustic import HERE
from tracker import Config, Tracker
from recovery import atomic_json, sha256, append_event
from evaluate import evaluate_directory


def decode(cache, lyrics, output, config=Config()):
    meta = json.loads((cache / "run.json").read_text())
    if meta["status"] != "complete" or any(sha256(cache / name) != meta[key] for name, key in
        [("emissions.npz", "emissions_sha256"), ("updates.json", "updates_sha256")]):
        raise ValueError("Incomplete or corrupted acoustic cache")
    lines = [x.strip() for x in lyrics.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
    tracker = Tracker(lines, meta["labels"], config)
    with np.load(cache / "emissions.npz") as data:
        log_probs, times = data["log_probs"], data["times"]
    updates = json.loads((cache / "updates.json").read_text())
    output.mkdir(parents=True, exist_ok=False)
    import shutil
    (output / "source").mkdir()
    for name in ("tracker.py", "decode.py"):
        shutil.copyfile(HERE / name, output / "source" / name)
    run = {"status": "running", "lyrics": str(lyrics.resolve()), "audio_info": meta["audio_info"],
           "config": config.as_dict(), "cache": str(cache.resolve()), "cache_run_sha256": sha256(cache / "run.json"),
           "lyrics_sha256": sha256(lyrics), "tracker_sha256": sha256(HERE / "tracker.py"),
           "timing": "causal cached acoustic compute and packet resampling plus measured CPU filtering; FIFO simulated availability"}
    atomic_json(output / "run.json", run)
    previous = 0.0
    for sequence, update in enumerate(updates):
        offset, frames = update["offset"], update["frames"]
        tick = perf_counter()
        prediction = tracker.accept(log_probs[offset:offset+frames], times[offset:offset+frames], update["prefix_end"])
        cpu = perf_counter() - tick
        elapsed = update["acoustic_seconds"] + update.get("preprocess_seconds", 0) + cpu
        start = max(previous, update["prefix_end"])
        previous = start + elapsed
        append_event(output / "events.jsonl", {"sequence": sequence, "prefix_end": update["prefix_end"],
                     "window_start": update["window_start"], "window_end": update["prefix_end"],
                     "inference_start": start, "inference_seconds": elapsed, "service_seconds": elapsed,
                     "queue_seconds": start-update["prefix_end"], "available_at": previous,
                     "tracker_seconds": cpu, **prediction})
    run["status"] = "complete"
    run["events_sha256"] = sha256(output / "events.jsonl")
    atomic_json(output / "run.json", run)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--lyrics", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--margin", type=float, default=1)
    p.add_argument("--blank-bias", type=float, default=0)
    p.add_argument("--garbage-penalty", type=float, default=100)
    a = p.parse_args()
    decode(a.cache, a.lyrics, a.output, Config(margin=a.margin, blank_bias=a.blank_bias, garbage_penalty=a.garbage_penalty))
    result = evaluate_directory(a.output, a.reference)
    print(json.dumps({k:result[k] for k in ["correct_line_coverage", "accuracy_when_predicting", "unacquired_lines", "real_time_factor", "end_to_end_seconds"]}))
