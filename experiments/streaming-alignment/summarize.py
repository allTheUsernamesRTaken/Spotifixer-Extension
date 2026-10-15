"""Pool availability-aware scores, freeze a development choice, save evidence."""
import argparse
import json
from pathlib import Path

from batch import identity, valid_completed
from evaluate import distribution
from recovery import HERE, ROOT, atomic_json, code_hash, sha256, utc_now


def pool(batch, window=None):
    manifest = json.loads((batch / "manifest.json").read_text(encoding="utf-8"))
    configs = {job["id"]: job for job in manifest["config"]["jobs"]}
    selected = [job for job in manifest["jobs"] if window is None or configs[job["id"]]["window"] == window]
    expected_count = sum(window is None or job["window"] == window for job in configs.values())
    if len(selected) != expected_count:
        raise ValueError("Not all scheduled songs have reached a terminal checkpoint")
    reports, events, runs = [], [], []
    for job in selected:
        destination = Path(job["output"])
        if not (destination / "evaluation.json").exists():
            raise ValueError(f"Missing evaluation for {job['id']}; do not silently exclude this song")
        reports.append(json.loads((destination / "evaluation.json").read_text()))
        events.extend(json.loads(line) for line in (destination / "events.jsonl").read_text().splitlines())
        runs.append(json.loads((destination / "run.json").read_text()))
    summed = {key: sum(report[key] for report in reports) for key in (
        "duration_seconds", "line_count", "sung_seconds", "correct_seconds", "predicted_sung_seconds",
        "abstained_sung_seconds", "unacquired_lines", "events", "event_abstentions", "inference_errors",
        "incorrect_jumps", "revisions", "nonsung_seconds", "predicted_nonsung_seconds", "service_seconds")}
    delays = [line["stable_acquisition_delay"] for report in reports for line in report["per_line"] if line["stable_acquisition_delay"] is not None]
    first_errors, final_errors = [], []
    for report in reports:
        first, last = {}, {}
        for event in report["boundary_events"]:
            first.setdefault(event["line_index"], event["signed_error_seconds"])
            last[event["line_index"]] = event["signed_error_seconds"]
        first_errors.extend(abs(value) for value in first.values())
        final_errors.extend(abs(value) for value in last.values())
    return {"song_count": len(reports), "window_seconds": window, **summed,
            "failed_songs": sum(r["status"] != "complete" for r in reports),
            "correct_line_coverage": summed["correct_seconds"] / summed["sung_seconds"],
            "accuracy_when_predicting": summed["correct_seconds"] / summed["predicted_sung_seconds"] if summed["predicted_sung_seconds"] else None,
            "sung_abstention_rate": summed["abstained_sung_seconds"] / summed["sung_seconds"],
            "stable_acquisition_delay_seconds": distribution(delays),
            "inference_seconds": distribution([e["inference_seconds"] for e in events]),
            "end_to_end_seconds": distribution([e["available_at"] - e["prefix_end"] for e in events]),
            "queue_seconds": distribution([e["queue_seconds"] for e in events]),
            "real_time_factor": summed["service_seconds"] / summed["duration_seconds"],
            "peak_gpu_allocated_bytes": max(r.get("peak_gpu_allocated_bytes", 0) for r in runs),
            "peak_gpu_reserved_bytes": max(r.get("peak_gpu_reserved_bytes", 0) for r in runs),
            "boundary_emission_coverage": len(first_errors) / summed["line_count"],
            "first_emitted_boundary_error_seconds": distribution(first_errors),
            "final_revised_boundary_error_seconds_retrospective": distribution(final_errors),
            "nonsung_prediction_rate": summed["predicted_nonsung_seconds"] / summed["nonsung_seconds"] if summed["nonsung_seconds"] else None,
            "model_load_seconds": distribution([r["model_load_seconds"] for r in runs if "model_load_seconds" in r]),
            "zero_audio_warmup_seconds": distribution([r["zero_audio_warmup_seconds"] for r in runs if "zero_audio_warmup_seconds" in r]),
            "first_prediction_available_at": [r.get("first_prediction_available_at") for r in runs]}


def freeze(batch):
    manifest = json.loads((batch / "manifest.json").read_text())
    if manifest["status"] != "complete":
        raise RuntimeError("Development sweep must complete before freezing")
    for job in manifest["config"]["jobs"]:
        if not valid_completed(batch / job["id"], identity(job)):
            raise RuntimeError(f"Development evidence hash mismatch: {job['id']}")
    rule_path = HERE / "configs/selection-rule.json"
    rule = json.loads(rule_path.read_text())
    candidates = [pool(batch, window) for window in rule["windows_seconds"]]
    selected = max(candidates, key=lambda report: (report["correct_line_coverage"], -report["window_seconds"]))
    selection_path = HERE / "configs/evaluation-selection.json"
    selection = json.loads(selection_path.read_text())
    frozen = {"frozen_at": utc_now(), "rule": rule, "rule_sha256": sha256(rule_path),
              "development_manifest_sha256": sha256(batch / "manifest.json"),
              "code_hash": code_hash(), "selected_window_seconds": selected["window_seconds"],
              "development_candidates": candidates, "evaluation_selection_sha256": sha256(selection_path)}
    if (HERE / "results/evaluation/manifest.json").exists():
        raise RuntimeError("Evaluation already launched; refusing to refreeze using later knowledge")
    (batch / "manifest-at-freeze.json").write_bytes((batch / "manifest.json").read_bytes())
    atomic_json(HERE / "configs/frozen.json", frozen)
    jobs = []
    for song in selection["songs"]:
        directory = Path("experiments/streaming-alignment/input/evaluation") / song["id"]
        jobs.append({"id": song["id"], "window": selected["window_seconds"],
                     "audio": (directory / "audio.wav").as_posix(), "lyrics": (directory / "lyrics.txt").as_posix(),
                     "reference": (directory / "reference.json").as_posix(),
                     "title": f"{song['artist']} — {song['title']} · {selected['window_seconds']} s",
                     "provenance": f"JamendoLyrics, revision {selection['revision']}; CC {song['license']}; {song['source']}"})
    atomic_json(HERE / "configs/evaluation.json", {"split": "fixed eight-song evaluation; no post-evaluation tuning; pretraining overlap unknown",
                "frozen_config_sha256": sha256(HERE / "configs/frozen.json"), "jobs": jobs})
    return frozen


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = freeze(args.batch.resolve()) if args.freeze else pool(args.batch.resolve())
    if args.output:
        atomic_json(args.output, result)
    print(json.dumps(result, indent=2))
