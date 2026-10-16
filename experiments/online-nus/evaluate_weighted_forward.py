"""Freeze all v10 predictions before reading evaluation-only annotations."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/streaming-alignment"))
from evaluate import evaluate_directory


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    songs = []
    for name in ("jam01", "jam02", "eval01", "eval05", "fresh08"):
        output = ROOT / f"experiments/online-nus/results/{name}-fulllex-weighted-forward-v10"
        run = json.loads((output / "run.json").read_text())
        assert run["status"] == "complete" and run["original_forward_weights"]
        assert run["events_sha256"] == sha(output / "events.jsonl")
        songs.append({"id": name, "output": str(output.relative_to(ROOT)),
                      "prediction_sha256": sha(output / "events.jsonl"),
                      "run_sha256": sha(output / "run.json")})
    freeze = ROOT / "experiments/online-nus/results/weighted-forward-v10-frozen.json"
    if not freeze.exists():
        freeze.write_text(json.dumps(songs, indent=2) + "\n")
    assert json.loads(freeze.read_text()) == songs
    # No reference file has been read above this point.
    for song in songs:
        output = ROOT / song["output"]
        run = json.loads((output / "run.json").read_text())
        report = evaluate_directory(output, Path(run["lyrics"]).with_name("reference.json"))
        song["metrics"] = {key: report[key] for key in (
            "correct_line_coverage", "accuracy_when_predicting", "unacquired_lines",
            "real_time_factor", "end_to_end_seconds", "sung_abstention_rate")}
        song["readiness_seconds"] = run["startup_roundtrip_seconds"]
        events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
        song["max_pruned_mass"] = max(e.get("max_pruned_mass", 0) for e in events)
        song["source_sha256"] = run["source_sha256"]
        song["evaluation_sha256"] = sha(output / "evaluation.json")
        song["passes_gate"] = (report["correct_line_coverage"] >= .85
                               and (report["accuracy_when_predicting"] or 0) >= .95
                               and report["end_to_end_seconds"]["p95"] < 2)
        print(song["id"], json.dumps(song["metrics"]))
    receipt = {"created_utc": datetime.now(timezone.utc).isoformat(),
               "plan_commit": "d16d9b0", "mode": "causal received-PCM replay; original-weight forward sum",
               "reference_role": "evaluation only after all five predictions frozen and hashed",
               "limits": "Inspected regression songs; transcript-conditioned mass is not calibrated correctness.",
               "decision": "passes frozen regression gates" if all(s["passes_gate"] for s in songs)
                           else "rejected for serving; fails frozen regression quality gate",
               "songs": songs}
    target = ROOT / "docs/evidence/2026-10-16/weighted-forward-v10.json"
    target.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
