"""Compare complete predicted lyric lines with CSD reference boundaries."""

import argparse
import json
import math
from pathlib import Path
import re
import statistics
import wave


def normalized(text):
    return re.sub(r"\W+", "", text.casefold())


def summarize(errors):
    ordered = sorted(abs(error) for error in errors)
    return {
        "count": len(ordered),
        "median_absolute_error_ms": round(statistics.median(ordered) * 1000, 2),
        "mean_absolute_error_ms": round(statistics.mean(ordered) * 1000, 2),
        "p95_absolute_error_ms": round(ordered[math.ceil(len(ordered) * 0.95) - 1] * 1000, 2),
        "max_absolute_error_ms": round(ordered[-1] * 1000, 2),
        "fraction_within_250ms": sum(error <= 0.25 for error in ordered) / len(ordered),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--references", type=Path, default=Path(__file__).parent / "input" / "csd")
    args = parser.parse_args()
    manifest = json.loads((args.references / "sources.json").read_text(encoding="utf-8"))
    report = {"source": manifest["record"], "license": manifest["license"], "samples": []}
    starts, ends, word_starts, word_ends = [], [], [], []
    for sample in manifest["samples"]:
        sample_id = sample["id"]
        reference_dir = args.references / sample_id
        prediction_dir = args.predictions / sample_id
        reference = json.loads((reference_dir / "reference.json").read_text(encoding="utf-8"))
        prediction = json.loads((prediction_dir / "alignment.json").read_text(encoding="utf-8"))
        segments = prediction["segments"]
        if len(reference) != len(segments) or any(
            normalized(expected["text"]) != normalized(actual["text"])
            for expected, actual in zip(reference, segments)
        ):
            parser.error(f"{sample_id}: missing, extra, or reordered lyric lines; cannot score by position")
        with wave.open(str(reference_dir / "audio.wav")) as audio:
            duration = audio.getnframes() / audio.getframerate()
        words = [word for segment in segments for word in segment["words"]]
        boundaries = [*segments, *words]
        if any(not (math.isfinite(item["start"]) and math.isfinite(item["end"])
                        and 0 <= item["start"] <= item["end"] <= duration + 0.05) for item in boundaries):
            parser.error(f"{sample_id}: invalid or out-of-bounds timestamps")
        if any(later["start"] < earlier["start"] for earlier, later in zip(words, words[1:])):
            parser.error(f"{sample_id}: nonmonotonic word starts")
        start_errors = [actual["start"] - expected["start"] for expected, actual in zip(reference, segments)]
        end_errors = [actual["end"] - expected["end"] for expected, actual in zip(reference, segments)]
        starts.extend(start_errors)
        ends.extend(end_errors)
        sample_report = {
            "id": sample_id,
            "song": sample["songname"],
            "duration_seconds": round(duration, 3),
            "line_starts": summarize(start_errors),
            "line_ends": summarize(end_errors),
            "zero_duration_words": sum(word["end"] <= word["start"] for word in words),
            "word_count": len(words),
            "run": json.loads((prediction_dir / "run.json").read_text(encoding="utf-8")),
            "per_line": [{"text": expected["text"], "reference_start": expected["start"],
                          "predicted_start": actual["start"], "start_error_ms": round(error * 1000, 2),
                          "reference_end": expected["end"], "predicted_end": actual["end"],
                          "end_error_ms": round((actual["end"] - expected["end"]) * 1000, 2)}
                         for expected, actual, error in zip(reference, segments, start_errors)],
        }
        word_reference_path = reference_dir / "reference_words.json"
        if word_reference_path.exists():
            word_reference = json.loads(word_reference_path.read_text(encoding="utf-8"))
            if len(word_reference) != len(words) or any(normalized(expected["text"]) != normalized(actual["word"])
                    for expected, actual in zip(word_reference, words)):
                parser.error(f"{sample_id}: supplied words do not match reference words; refusing partial word scoring")
            start_errors = [actual["start"] - expected["start"] for expected, actual in zip(word_reference, words)]
            end_errors = [actual["end"] - expected["end"] for expected, actual in zip(word_reference, words)]
            word_starts.extend(start_errors)
            word_ends.extend(end_errors)
            sample_report["word_starts"] = summarize(start_errors)
            sample_report["word_ends"] = summarize(end_errors)
        report["samples"].append(sample_report)
    report["line_starts"] = summarize(starts)
    report["line_ends"] = summarize(ends)
    if word_starts:
        report["word_starts"] = summarize(word_starts)
        report["word_ends"] = summarize(word_ends)
    destination = args.predictions / "evaluation.json"
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"line_starts": report["line_starts"], "line_ends": report["line_ends"]}, indent=2))
    print(f"Detailed evaluation: {destination.resolve()}")


if __name__ == "__main__":
    main()
