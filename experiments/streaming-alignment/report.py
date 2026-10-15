"""Generate a self-contained local replay bundle and compact result evidence."""
import argparse
import json
from pathlib import Path
import shutil

from recovery import HERE, atomic_json, sha256, utc_now


def generate(batch):
    manifest = json.loads((batch / "manifest.json").read_text(encoding="utf-8"))
    songs, summary = [], []
    jobs = {job["id"]: job for job in manifest["config"]["jobs"]}
    for job in manifest["jobs"]:
        output = Path(job["output"])
        if not (output / "evaluation.json").exists():
            summary.append({"id": job["id"], "status": job["status"], "missing_measurements": True})
            continue
        run = json.loads((output / "run.json").read_text(encoding="utf-8"))
        evaluation = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))
        events = [json.loads(line) for line in (output / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        config = jobs[job["id"]]
        audio_target = output / "audio.wav"
        if not audio_target.exists() or sha256(audio_target) != sha256(config["audio"]):
            shutil.copyfile(config["audio"], audio_target)
        lines = [line.strip() for line in Path(config["lyrics"]).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        songs.append({"id": job["id"], "title": config.get("title", job["id"]), "lines": lines,
                      "provenance": config.get("provenance", "Local fixture"),
                      "audio_url": f"{job['id']}/audio.wav", "run": run, "events": events, "evaluation": evaluation})
        summary.append({"id": job["id"], "status": job["status"], "identity": job["identity"],
                        "metrics": {k: v for k, v in evaluation.items() if k not in ("per_line", "boundary_events", "jumps", "backward_jumps")},
                        "runtime": {k: run.get(k) for k in ("gpu", "torch", "whisper", "model_load_seconds", "zero_audio_warmup_seconds", "processing_wall_seconds", "peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes")}})
    if not songs:
        raise RuntimeError("No evaluated output exists; cannot generate a replay")
    data = json.dumps({"generated_at": utc_now(), "songs": songs}, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    html = (HERE / "replay.html").read_text(encoding="utf-8").replace("__DATA__", data)
    (batch / "replay.html").write_text(html, encoding="utf-8")
    atomic_json(batch / "summary.json", {"generated_at": utc_now(), "batch": batch.name, "songs": summary})
    print(f"Replay: {batch / 'replay.html'}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    args = parser.parse_args()
    generate(args.batch.resolve())
