"""Independent availability-aware evaluation. Only this stage reads references."""
import argparse
import json
import math
from pathlib import Path
import statistics
import re

from recovery import atomic_json


def validate_reference_text(reference, lyrics):
    normalize = lambda text: re.sub(r"[^a-z0-9]", "", text.lower())
    if len(reference) != len(lyrics) or any(normalize(line["text"]) != normalize(text)
                                           for line, text in zip(reference, lyrics)):
        raise ValueError("Reference text/order differs from supplied plain lyrics")


def percentile(values, quantile):
    values = sorted(values)
    return values[max(0, math.ceil(quantile * len(values)) - 1)] if values else None


def distribution(values):
    return {"count": len(values), "p50": statistics.median(values) if values else None,
            "p95": percentile(values, 0.95), "max": max(values) if values else None}


def validate_events(events, duration, line_count):
    previous_available, previous_prefix = 0.0, 0.0
    for sequence, event in enumerate(events):
        for key in ("prefix_end", "window_start", "window_end", "inference_start", "inference_seconds",
                    "service_seconds", "queue_seconds", "available_at"):
            if not isinstance(event.get(key), (int, float)) or not math.isfinite(event[key]):
                raise ValueError(f"Nonfinite or missing {key}")
        if (event["sequence"] != sequence or event["prefix_end"] <= previous_prefix
                or not 0 <= event["window_start"] <= event["window_end"] == event["prefix_end"] <= duration + 1e-4
                or event["inference_start"] < max(event["prefix_end"], previous_available)
                or event["inference_seconds"] < 0 or event["service_seconds"] < event["inference_seconds"]
                or abs(event["inference_start"] + event["service_seconds"] - event["available_at"]) > 1e-6
                or abs(event["inference_start"] - event["prefix_end"] - event["queue_seconds"]) > 1e-6):
            raise ValueError("Invalid causal event contract")
        index = event["line_index"]
        if index is not None and (type(index) is not int or not 0 <= index < line_count):
            raise ValueError("Invalid lyric index")
        boundary = event.get("boundary")
        if boundary is not None and (index is None or not math.isfinite(boundary) or not 0 <= boundary <= event["prefix_end"]):
            raise ValueError("Invalid inferred boundary")
        previous_available, previous_prefix = event["available_at"], event["prefix_end"]


def evaluate(events, reference, duration, run_status="complete"):
    for index, line in enumerate(reference):
        if not all(math.isfinite(line[k]) for k in ("start", "end")) or not 0 <= line["start"] < line["end"] <= duration + 0.05:
            raise ValueError(f"Invalid reference interval {index}")
    validate_events(events, duration, len(reference))
    # Exact interval integration; no nearest-frame sampling or retrospective fixes.
    intervals = []
    for i, event in enumerate(events):
        start = event["available_at"]
        # Fatal failure has no evidence after the last completed event. Retain
        # all remaining sung time in the denominator as abstention.
        end = events[i + 1]["available_at"] if i + 1 < len(events) else (duration if run_status == "complete" else start)
        if start < duration and end > start:
            intervals.append((start, min(end, duration), event["line_index"]))
    per_line, delays = [], []
    totals = {"sung_seconds": 0.0, "correct_seconds": 0.0, "predicted_sung_seconds": 0.0,
              "abstained_sung_seconds": 0.0}
    for index, line in enumerate(reference):
        start, end = line["start"], min(line["end"], duration)
        length = end - start
        correct, predicted, stretches = 0.0, 0.0, []
        for left, right, prediction in intervals:
            overlap_start, overlap_end = max(start, left), min(end, right)
            if overlap_end <= overlap_start:
                continue
            if prediction is not None:
                predicted += overlap_end - overlap_start
            if prediction == index:
                correct += overlap_end - overlap_start
                if stretches and abs(stretches[-1][1] - overlap_start) < 1e-7:
                    stretches[-1][1] = overlap_end
                else:
                    stretches.append([overlap_start, overlap_end])
        stable_for = min(1.0, length)
        acquisition = next((left - start for left, right in stretches if right - left + 1e-7 >= stable_for), None)
        if acquisition is not None:
            delays.append(acquisition)
        per_line.append({"line_index": index, **line, "correct_seconds": correct,
                         "coverage": correct / length, "predicted_seconds": predicted,
                         "stable_acquisition_delay": acquisition, "required_stability_seconds": stable_for})
        totals["sung_seconds"] += length
        totals["correct_seconds"] += correct
        totals["predicted_sung_seconds"] += predicted
        totals["abstained_sung_seconds"] += length - predicted
    jumps, backwards, previous_index, boundary_events = [], [], None, []
    for event in events:
        index = event["line_index"]
        if index is not None:
            if previous_index is not None and abs(index - previous_index) > 1:
                active = [i for i, line in enumerate(reference) if line["start"] <= event["available_at"] < line["end"]]
                jumps.append({"from": previous_index, "to": index, "available_at": event["available_at"],
                              "incorrect": index not in active})
            if previous_index is not None and index < previous_index:
                backwards.append({"from": previous_index, "to": index, "available_at": event["available_at"]})
            previous_index = index
        if event.get("boundary") is not None:
            boundary_events.append({"line_index": index, "start": event["boundary"],
                                    "available_at": event["available_at"],
                                    "signed_error_seconds": event["boundary"] - reference[index]["start"]})
    first, last = {}, {}
    for boundary in boundary_events:
        first.setdefault(boundary["line_index"], boundary)
        last[boundary["line_index"]] = boundary
    # Silence is measured against the union of reference intervals.
    boundaries = sorted({0.0, duration, *[min(duration, line[k]) for line in reference for k in ("start", "end")]})
    nonsung, hallucinated = 0.0, 0.0
    for left, right in zip(boundaries, boundaries[1:]):
        middle = (left + right) / 2
        if any(line["start"] <= middle < line["end"] for line in reference):
            continue
        nonsung += right - left
        hallucinated += sum(max(0.0, min(right, b) - max(left, a)) for a, b, p in intervals if p is not None)
    service = [event["service_seconds"] for event in events]
    # Count physical display time once, including gaps. The legacy sung-only
    # denominator above counts each reference line, including overlaps, and is
    # retained unchanged for historical comparisons.
    displayed = sum(right-left for left,right,prediction in intervals if prediction is not None)
    return {"status": run_status, "duration_seconds": duration, "line_count": len(reference), **totals,
            "displayed_seconds": displayed,
            "display_precision": totals["correct_seconds"] / displayed if displayed else None,
            "correct_line_coverage": totals["correct_seconds"] / totals["sung_seconds"] if totals["sung_seconds"] else None,
            "accuracy_when_predicting": totals["correct_seconds"] / totals["predicted_sung_seconds"] if totals["predicted_sung_seconds"] else None,
            "sung_abstention_rate": totals["abstained_sung_seconds"] / totals["sung_seconds"] if totals["sung_seconds"] else None,
            "stable_acquisition_delay_seconds": distribution(delays), "unacquired_lines": len(reference) - len(delays),
            "inference_seconds": distribution([event["inference_seconds"] for event in events]),
            "end_to_end_seconds": distribution([event["available_at"] - event["prefix_end"] for event in events]),
            "queue_seconds": distribution([event["queue_seconds"] for event in events]),
            "real_time_factor": sum(service) / duration, "service_seconds": sum(service),
            "events": len(events), "event_abstentions": sum(e["line_index"] is None for e in events),
            "inference_errors": sum(bool(e.get("error")) for e in events),
            "jumps": jumps, "incorrect_jumps": sum(j["incorrect"] for j in jumps), "backward_jumps": backwards,
            "revisions": sum(len(e.get("revisions", [])) for e in events),
            "boundary_emission_coverage": len(first) / len(reference) if reference else None,
            "first_emitted_boundary_error_seconds": distribution([abs(b["signed_error_seconds"]) for b in first.values()]),
            "final_revised_boundary_error_seconds_retrospective": distribution([abs(b["signed_error_seconds"]) for b in last.values()]),
            "boundary_events": boundary_events, "nonsung_seconds": nonsung,
            "predicted_nonsung_seconds": hallucinated,
            "nonsung_prediction_rate": hallucinated / nonsung if nonsung else None,
            "first_prediction_available_at": next((e["available_at"] for e in events if e["line_index"] is not None), None),
            "per_line": per_line}


def evaluate_directory(output, references):
    run = json.loads((output / "run.json").read_text(encoding="utf-8"))
    events = [json.loads(line) for line in (output / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    reference = json.loads(references.read_text(encoding="utf-8"))
    lyrics = [line.strip() for line in Path(run["lyrics"]).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    validate_reference_text(reference, lyrics)
    report = evaluate(events, reference, run["audio_info"]["duration_seconds"], run["status"])
    atomic_json(output / "evaluation.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate_directory(args.output, args.references)
    print(json.dumps({key: result[key] for key in ("correct_line_coverage", "sung_abstention_rate", "unacquired_lines")}))
