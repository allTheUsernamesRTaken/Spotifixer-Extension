"""Save compact, Git-friendly evidence from completed strict evaluations."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SUITES = {
    "csd": ROOT / "results",
    "jamendo": ROOT / "results/jamendo",
    "jamendo-vocals": ROOT / "results/jamendo-vocals",
}
report = {"run_date": "2026-10-14", "suites": {}}
for suite, directory in SUITES.items():
    models = {}
    for evaluation in sorted(directory.glob("*/evaluation.json")):
        data = json.loads(evaluation.read_text(encoding="utf-8"))
        model = {key: value for key, value in data.items() if key != "samples"}
        model["samples"] = []
        for sample in data["samples"]:
            sample = {key: value for key, value in sample.items() if key != "per_line"}
            sample["run"] = {key: value for key, value in sample["run"].items()
                             if key not in ("audio", "lyrics", "ffmpeg")}
            model["samples"].append(sample)
        models[evaluation.parent.name] = model
    sources = json.loads((ROOT / "input" / suite / "sources.json").read_text(encoding="utf-8"))
    report["suites"][suite] = {"sources": sources, "models": models}
    if suite == "jamendo-vocals":
        report["suites"][suite]["separation"] = {
            sample["id"]: json.loads((ROOT / "input" / suite / sample["id"] / "separation.json").read_text())
            for sample in sources["samples"]
        }
destination = ROOT / "benchmark_summary.json"
destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
for suite, data in report["suites"].items():
    print(suite)
    for model, results in data["models"].items():
        starts = results["line_starts"]
        word = results.get("word_starts", {})
        print(model, "lines", starts["count"], "median", starts["median_absolute_error_ms"],
              "within250", round(starts["fraction_within_250ms"] * 100, 1),
              "wordmedian", word.get("median_absolute_error_ms"))
print("Saved", destination)
