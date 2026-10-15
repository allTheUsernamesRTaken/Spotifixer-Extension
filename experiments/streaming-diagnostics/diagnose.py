"""Privileged error analysis of frozen replay events; never deployment scores.

No new audio inference occurs. Annotation-based oracles and zero-delay schedules
are counterfactual diagnostics. They must not be presented as model improvements.
The original benchmark source and artifacts are read only.
"""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "experiments/streaming-alignment"
sys.path.insert(0, str(BASELINE))
from engine import Config, PositionTracker
from evaluate import evaluate, validate_reference_text
from recovery import atomic_json, sha256, utc_now


def active_line(reference, timestamp):
    """Latest-starting active reference; overlaps are explicitly not an upper bound."""
    candidates = [(line["start"], index) for index, line in enumerate(reference)
                  if line["start"] <= timestamp < line["end"]]
    return max(candidates)[1] if candidates else None


def received_words(words, start, end):
    # Even the privileged oracle cannot emit a word before its annotated end.
    return [{"text": word["text"], "start": word["start"], "end": word["end"]}
            for word in words if start <= word["start"] <= word["end"] <= end]


def zero_delay(events):
    result = deepcopy(events)
    for event in result:
        event.update(inference_start=event["prefix_end"], available_at=event["prefix_end"],
                     inference_seconds=0.0, service_seconds=0.0, queue_seconds=0.0,
                     preprocess_seconds=0.0)
    return result


def oracle_events(events, reference, words, lyrics, config):
    tracker = PositionTracker(lyrics, config)
    lines, lexical = [], []
    for original in events:
        line = deepcopy(original)
        line.update(line_index=active_line(reference, original["prefix_end"]),
                    boundary=None, revisions=[], error=None)
        lines.append(line)
        matched = deepcopy(original)
        visible = received_words(words, original["window_start"], original["prefix_end"])
        matched.update(tracker.select(visible, original["prefix_end"]), error=None,
                       words=visible, transcript=" ".join(word["text"] for word in visible))
        lexical.append(matched)
    return lines, lexical


def sampled_line_events(reference, duration, stride):
    """Perfect-label cadence probe: privileged, zero compute, no prediction."""
    times = [min(index * stride, duration) for index in range(1, int(duration / stride) + 1)]
    if not times or times[-1] < duration - 1e-9:
        times.append(duration)
    return [{"sequence": sequence, "prefix_end": endpoint, "window_start": max(0, endpoint - 10),
             "window_end": endpoint, "inference_start": endpoint, "inference_seconds": 0.0,
             "service_seconds": 0.0, "queue_seconds": 0.0, "available_at": endpoint,
             "line_index": active_line(reference, endpoint), "boundary": None,
             "revisions": [], "error": None} for sequence, endpoint in enumerate(times)]


def compact(report):
    keys = ("sung_seconds", "correct_seconds", "correct_line_coverage", "accuracy_when_predicting",
            "sung_abstention_rate", "line_count", "unacquired_lines", "events", "incorrect_jumps")
    return {key: report[key] for key in keys}


def event_diagnostics(events, reference):
    predicted = [event for event in events if event["line_index"] is not None]
    def correct_at(event, timestamp):
        line = reference[event["line_index"]]
        return line["start"] <= timestamp < line["end"]
    anchored = [event for event in predicted if event.get("last_matched_word_end") is not None]
    return {
        "events": len(events), "predicted_events": len(predicted),
        "abstention_reasons": dict(Counter(event["reason"] for event in events if event["line_index"] is None)),
        "nonempty_transcript_without_accepted_words": sum(bool(event.get("transcript", "").strip())
                                                       and not event.get("words") for event in events),
        "correct_index_at_prefix_end": sum(correct_at(event, event["prefix_end"]) for event in predicted),
        "correct_index_at_delivery": sum(correct_at(event, event["available_at"]) for event in predicted),
        "events_with_word_end": len(anchored),
        "correct_index_at_last_matched_word_end": sum(correct_at(event, event["last_matched_word_end"] - 1e-6)
                                                       for event in anchored),
        "matched_word_age_seconds_mean": sum(event["prefix_end"] - event["last_matched_word_end"]
                                               for event in anchored) / len(anchored) if anchored else None,
    }


def analyze_job(specification, output):
    reference_path = ROOT / specification["reference"]
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    lyrics = [line.strip() for line in (ROOT / specification["lyrics"]).read_text(encoding="utf-8-sig").splitlines()
              if line.strip()]
    validate_reference_text(reference, lyrics)
    word_path = reference_path.with_name("reference_words.json")
    if word_path.exists():
        words = json.loads(word_path.read_text(encoding="utf-8"))
    else:
        word_path = reference_path.with_name("metadata.json")
        words = json.loads(word_path.read_text(encoding="utf-8"))["words"]
    if not words or any(word["start"] > word["end"] for word in words):
        raise ValueError("Invalid/missing word annotations")
    run_path, events_path = output / "run.json", output / "events.jsonl"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    if run["status"] != "complete":
        raise ValueError("Diagnostics require a completed original job")
    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    config = Config(**run["config"])
    line_oracle, word_oracle = oracle_events(events, reference, words, lyrics, config)
    variants = {
        "recorded_baseline": events,
        "recorded_predictions_zero_compute_delay": zero_delay(events),
        "perfect_sampled_line_recorded_schedule": line_oracle,
        "perfect_sampled_line_zero_delay": zero_delay(line_oracle),
        "perfect_completed_words_recorded_schedule": word_oracle,
        "perfect_completed_words_zero_delay": zero_delay(word_oracle),
    }
    for stride in (1.0, 0.5, 0.25):
        variants[f"perfect_sampled_line_{stride:g}s_zero_delay"] = sampled_line_events(
            reference, run["audio_info"]["duration_seconds"], stride)
    scores = {name: compact(evaluate(value, reference, run["audio_info"]["duration_seconds"]))
              for name, value in variants.items()}
    saved = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))
    if abs(scores["recorded_baseline"]["correct_line_coverage"] - saved["correct_line_coverage"]) > 1e-9:
        raise ValueError("Original score did not reproduce")
    return {"id": specification["id"], "title": specification["title"], "variants": scores,
            "events": event_diagnostics(events, reference),
            "hashes": {"events": sha256(events_path), "run": sha256(run_path),
                       "reference_lines": sha256(reference_path), "reference_words_source": sha256(word_path)}}


def pooled(jobs):
    result = {}
    for name in jobs[0]["variants"]:
        entries = [job["variants"][name] for job in jobs]
        sung = sum(entry["sung_seconds"] for entry in entries)
        correct = sum(entry["correct_seconds"] for entry in entries)
        result[name] = {"correct_line_coverage": correct / sung, "correct_seconds": correct,
                        "sung_seconds": sung, "unacquired_lines": sum(entry["unacquired_lines"] for entry in entries),
                        "line_count": sum(entry["line_count"] for entry in entries)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "evaluation"), default="development")
    args = parser.parse_args()
    source = BASELINE / "results" / ("development-final" if args.split == "development" else "evaluation")
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    # Isolate the frozen 10-second baseline, rather than pooling repeated recordings/configs.
    selected = [job for job in manifest["config"]["jobs"] if job["window"] == 10]
    jobs = []
    for job in selected:
        jobs.append(analyze_job(job, source / job["id"]))
        print(f"Analyzed {args.split}/{job['id']}", flush=True)
    report = {"generated_at": utc_now(), "diagnostic_source_sha256": sha256(Path(__file__)),
              "baseline_source_hashes": {name: sha256(BASELINE / name) for name in ("engine.py", "evaluate.py", "recovery.py")},
              "split": args.split, "model_inference_runs": 0,
              "warning": "Privileged annotation-based diagnostics and counterfactual schedules, not deployable model scores or new held-out results.",
              "interpretation": {
                  "zero_delay": "Same frozen predictions at audio-prefix time, with all compute and queue delay removed. A counterfactual, not a speed optimization.",
                  "line_oracle": "Reference line active at prefix endpoint; two-second sampling retained. Latest-starting line wins annotation overlaps. Not a mathematical upper bound or prediction of future transitions.",
                  "word_oracle": "Perfect reference words and word times fed through unchanged lexical tracker; only words fully inside received window and completed by prefix endpoint. Recognition is replaced by an oracle.",
                  "recorded_schedule": "Original measured availability schedule reused. Oracle computation is not measured or represented as real inference latency.",
              }, "pooled": pooled(jobs), "jobs": jobs}
    destination = Path(__file__).parent / "results" / f"{args.split}.json"
    atomic_json(destination, report)
    # Compact aggregate evidence is tracked; raw per-song diagnostics remain ignored.
    summary = {key: value for key, value in report.items() if key != "jobs"}
    summary["song_count"] = len(jobs)
    summary["input_receipts"] = [{"id": job["id"], "hashes": job["hashes"]} for job in jobs]
    atomic_json(Path(__file__).parent / f"{args.split}_summary.json", summary)
    print(json.dumps({"path": str(destination), "pooled": report["pooled"]}, indent=2))


if __name__ == "__main__":
    main()
