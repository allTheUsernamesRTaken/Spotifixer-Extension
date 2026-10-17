"""Freeze the matched 20-song/73-song five-regression received replay review.

This records descriptive prediction availability, metrics and fixed selectivity
diagnostics. It does not choose a threshold or checkpoint, and does not claim a
training-speed, convergence, quality, or scaling result.
"""
import argparse
import json
from pathlib import Path

from data import atomic_json, sha256
from evaluate_selectivity import evaluate_run
from recovery import utc_now


ARMS = ("20", "73")
CONTRACT_FIELDS = ("onset_parent_sha256", "seed", "lr", "steps", "warmup",
                   "loss", "sampling", "valid_rows_sha256")
SCORE_FIELDS = (
    "correct_line_coverage", "display_precision", "unacquired_lines",
    "sung_abstention_rate", "predicted_nonsung_seconds", "real_time_factor",
    "end_to_end_seconds", "queue_seconds", "stable_acquisition_delay_seconds",
    "first_prediction_available_at", "incorrect_jumps", "backward_jumps",
)


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _compact_metrics(score):
    result = {}
    for key in SCORE_FIELDS:
        value = score.get(key)
        if key in ("incorrect_jumps", "backward_jumps"):
            result[key + "_count"] = len(value) if isinstance(value, list) else value
        else:
            result[key] = value
    return result


def _review(args):
    if args.output.exists():
        raise FileExistsError("Preserve frozen review")

    manifest_path = args.inputs / "manifest.json"
    inputs = _json(manifest_path)
    _require(inputs.get("status") == "complete", "Regression inputs must be complete")
    _require(len(inputs.get("songs", [])) == 5, "Expected the frozen five-song input set")
    _require([row["id"] for row in inputs["songs"]] ==
             ["jam01", "jam02", "eval01", "eval05", "fresh08"],
             "Unexpected frozen regression identities or order")

    training_runs = {"20": _json(args.small_training), "73": _json(args.full_training)}
    contracts = {arm: training_runs[arm]["contract"] for arm in ARMS}
    for arm in ARMS:
        run = training_runs[arm]
        _require(run.get("status") == "checkpointed_budget_stop" and
                 run.get("step") == 100 and run.get("stop_reason") == "review",
                 f"{arm}-song training run is not the step-100 review checkpoint")
    for field in CONTRACT_FIELDS:
        _require(contracts["20"].get(field) == contracts["73"].get(field),
                 "Training contracts differ at " + field)

    batches = {}
    for arm in ARMS:
        path = args.batch / arm / "batch.json"
        batch = _json(path)
        _require(batch.get("status") == "complete", "Both received batches must complete")
        contract = batch["contract"]
        _require(contract.get("inputs_sha256") == sha256(manifest_path),
                 f"{arm}-song batch input manifest changed")
        _require(contract.get("checkpoint_sha256"), "Missing bound checkpoint hash")
        _require(contract.get("song_ids") == [row["id"] for row in inputs["songs"]],
                 f"{arm}-song batch identities changed")
        batches[arm] = batch

    batch_contracts = {arm: batches[arm]["contract"] for arm in ARMS}
    for field in ("inputs_sha256", "statistics_sha256", "runtime_source_sha256",
                  "evaluation_source_sha256", "device", "mode"):
        _require(batch_contracts["20"].get(field) == batch_contracts["73"].get(field),
                 "Batch runtime/input contracts differ at " + field)
    for arm in ARMS:
        _require(isinstance(batch_contracts[arm].get("source_sha256"), str),
                 f"Missing {arm}-song batch-runner source hash")

    songs = []
    for row in inputs["songs"]:
        arms = []
        run_records = {}
        for arm in ARMS:
            directory = args.batch / arm / row["id"]
            run_path = directory / "run.json"
            events_path = directory / "events.jsonl"
            score_path = directory / "evaluation.json"
            run = _json(run_path)
            score = _json(score_path)
            result_rows = [entry for entry in batches[arm]["results"] if entry.get("id") == row["id"]]
            _require(len(result_rows) == 1, f"Missing or duplicate {arm}/{row['id']} batch receipt")
            receipt = result_rows[0]
            _require(run.get("status") == "complete", f"Incomplete {arm}/{row['id']} replay")
            _require(sha256(run_path) == receipt.get("run_sha256"), "Batch run receipt hash differs")
            _require(sha256(events_path) == receipt.get("events_sha256"), "Batch event receipt hash differs")
            _require(sha256(score_path) == receipt.get("evaluation_sha256"), "Batch evaluation receipt hash differs")
            _require(run.get("audio_sha256") == row.get("prepared_audio_sha256") and
                     run.get("lyrics_sha256") == row.get("lyrics_sha256"),
                     f"Frozen audio/lyrics differ for {row['id']}")
            _require(run.get("checkpoint_sha256") == batch_contracts[arm].get("checkpoint_sha256"),
                     f"Replay checkpoint does not match {arm}-song batch contract")
            _require(run.get("training_contract") == contracts[arm],
                     f"Replay training contract does not match {arm}-song run")
            for run_field, batch_field in (("statistics_sha256", "statistics_sha256"),
                                           ("device", "device")):
                _require(run.get(run_field) == batch_contracts[arm].get(batch_field),
                         f"Replay and batch differ at {arm}-song {run_field}")
            _require(run.get("source_sha256") == batch_contracts[arm].get("runtime_source_sha256"),
                     f"Replay runtime source hashes differ from {arm}-song batch")

            checkpoint_source = Path(run["checkpoint_source"])
            export_path = checkpoint_source.with_suffix(".json")
            export = _json(export_path)
            _require(sha256(checkpoint_source) == run.get("checkpoint_sha256") == export.get("output_sha256"),
                     "Exported checkpoint hash binding differs")
            _require(export.get("source_checkpoint_sha256") == training_runs[arm].get("latest_sha256"),
                     "Export source does not match training latest checkpoint")
            _require(run.get("checkpoint_step") == 100 and export.get("step") == 100,
                     "Replay checkpoint is not step 100")

            arms.append({
                "arm": arm,
                "run_sha256": sha256(run_path),
                "events_sha256": sha256(events_path),
                "evaluation_sha256": sha256(score_path),
                "checkpoint_sha256": run["checkpoint_sha256"],
                "readiness_seconds": run.get("readiness_seconds"),
                "runtime": {
                    "statistics_sha256": run.get("statistics_sha256"),
                    "pronunciation_sha256": run.get("pronunciation_sha256"),
                    "source_sha256": run.get("source_sha256"),
                    "tracker_config": run.get("tracker_config"),
                    "device": run.get("device"),
                },
                "metrics": _compact_metrics(score),
                "fixed_selectivity": evaluate_run(
                    directory, Path(row["audio_source"]).with_name("reference.json"),
                    "conditional_line_mass"),
            })
            run_records[arm] = run

        for key in ("audio_sha256", "lyrics_sha256", "statistics_sha256",
                    "pronunciation_sha256", "source_sha256", "tracker_config", "device"):
            _require(run_records["20"].get(key) == run_records["73"].get(key),
                     f"Unmatched runtime/input condition for {row['id']}: {key}")
        _require(len(arms[0]["fixed_selectivity"]["rows"]) == 6 and
                 len(arms[1]["fixed_selectivity"]["rows"]) == 6,
                 "Expected all six fixed selectivity points")
        songs.append({"id": row["id"], "same_audio_lyrics_statistics_runtime": True,
                      "arms": arms})

    small_run = training_runs["20"]
    small_path = args.small_training
    draw_ledger = small_run.get("draws", [])
    _require(len(draw_ledger) == 100, "20-song run must contain its 100-step draw ledger")
    musdb_draws = [example for draw in draw_ledger for example in draw.get("examples", [])
                   if example.get("source") == "MUSDB"]
    musdb_songs = {example["id"] for example in musdb_draws}
    musdb_rows = {(example["id"], example["line"]) for example in musdb_draws}
    _require(len(musdb_draws) == 200 and len(musdb_songs) == 20,
             "20-song draw ledger does not show 200 draws across 20 songs")
    draw_summary = {
        "20": {"ledger_available": True, "steps": len(draw_ledger),
               "musdb_example_draws": len(musdb_draws), "distinct_songs": len(musdb_songs),
               "distinct_song_line_rows": len(musdb_rows),
               "sampled_frames": sum(example.get("frames", 0) for example in musdb_draws)},
        "73": {"ledger_available": bool(training_runs["73"].get("draws")),
               "exposure": "unavailable; run metadata has no full draw ledger"},
    }

    report = {
        "schema": 1,
        "recorded_at": utc_now(),
        "meaning": "descriptive matched step-100 received replay comparison on five previously exposed regressions",
        "source_sha256": sha256(Path(__file__)),
        "input_manifest_sha256": sha256(manifest_path),
        "training_run_sha256": {arm: sha256(path) for arm, path in
                                (("20", args.small_training), ("73", args.full_training))},
        "training_latest_sha256": {arm: training_runs[arm].get("latest_sha256") for arm in ARMS},
        "batch_sha256": {arm: sha256(args.batch / arm / "batch.json") for arm in ARMS},
        "batch_runner_source_sha256": {arm: batch_contracts[arm]["source_sha256"] for arm in ARMS},
        "batch_contracts": {arm: batch_contracts[arm] for arm in ARMS},
        "draw_exposure": draw_summary,
        "songs": songs,
        "limits": "five previously exposed regressions; all scores descriptive; six fixed confidence filters preserve original prediction clocks and add unmeasured filter cost; 73-song row exposure unavailable; no threshold or checkpoint selected; no causal runtime, convergence, quality, or scaling claim",
    }
    atomic_json(args.output, report)
    summary = [{"id": song["id"], "arms": [
        {"arm": arm["arm"], **{key: arm["metrics"].get(key) for key in
         ("correct_line_coverage", "display_precision", "unacquired_lines",
          "first_prediction_available_at")}} for arm in song["arms"]]}
        for song in songs]
    print(json.dumps({"draw_exposure": draw_summary, "songs": summary}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("batch", "inputs", "small-training", "full-training", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    _review(parser.parse_args())
