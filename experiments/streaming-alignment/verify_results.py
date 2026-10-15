"""Independent 1 ms midpoint integration of saved availability-aware scores."""
import argparse
import json
from pathlib import Path

import numpy as np

from batch import identity, valid_completed
from recovery import HERE, atomic_json, sha256, utc_now


def verify(batch):
    manifest = json.loads((batch / "manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Audit requires a complete batch, including every scheduled song")
    reports = []
    for config in manifest["config"]["jobs"]:
        output = batch / config["id"]
        if not valid_completed(output, identity(config)):
            raise ValueError(f"Invalid current-source receipt: {config['id']}")
        reference = json.loads(Path(config["reference"]).read_text())
        evaluation = json.loads((output / "evaluation.json").read_text())
        events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
        available = np.array([event["available_at"] for event in events])
        predictions = np.array([-1, *[event["line_index"] if event["line_index"] is not None else -1 for event in events]])
        correct, abstained, tolerance = 0.0, 0.0, 0.0
        for index, line in enumerate(reference):
            end = min(line["end"], evaluation["duration_seconds"])
            length = end - line["start"]
            count = max(1, int(np.ceil(length / .001)))
            step = length / count
            times = line["start"] + (np.arange(count) + .5) * step
            selected = predictions[np.searchsorted(available, times, side="right")]
            correct += float(np.mean(selected == index)) * length
            abstained += float(np.mean(selected == -1)) * length
            tolerance += step * (np.sum((available >= line["start"]) & (available <= end)) + 1)
        correct_error = abs(correct - evaluation["correct_seconds"])
        abstention_error = abs(abstained - evaluation["abstained_sung_seconds"])
        if max(correct_error, abstention_error) > tolerance + 1e-7:
            raise ValueError(f"Independent score disagreement: {config['id']}")
        reports.append({"id": config["id"], "correct_seconds_difference": correct_error,
                        "abstained_seconds_difference": abstention_error, "tolerance_seconds": tolerance,
                        "events_sha256": sha256(output / "events.jsonl"),
                        "evaluation_sha256": sha256(output / "evaluation.json")})
    result = {"verified_at": utc_now(), "status": "pass", "method": "independent 1 ms midpoint sampling",
              "auditor_sha256": sha256(Path(__file__)), "batch": batch.name, "songs": reports}
    atomic_json(batch / "verification.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.batch.resolve())
    print(json.dumps({"batch": result["batch"], "status": result["status"], "audited_songs": len(result["songs"])}))
