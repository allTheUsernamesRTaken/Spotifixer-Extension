"""Run complete, timed model jobs and the strict evaluator; keep console evidence."""

import argparse
from pathlib import Path
import subprocess
import sys
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("csd", "jamendo", "jamendo-vocals"), required=True)
    parser.add_argument("--models", nargs="+", default=["sofa", "stars", "base.en", "mms-fa"])
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    references = root / "input" / args.dataset
    ids = [sample["id"] for sample in json.loads((references / "sources.json").read_text())["samples"]]
    results = root / "results" if args.dataset == "csd" else root / "results" / args.dataset
    failures = []
    for model in args.models:
        for sample in ids:
            out = results / model / sample
            out.mkdir(parents=True, exist_ok=True)
            command = [sys.executable, "-u"]
            if model in ("sofa", "stars"):
                command += [f"align_{model}.py"]
            elif model in ("mms-fa", "wav2vec2-base-960h"):
                command += ["align_ctc.py", "--model", model]
                if args.dataset != "csd":
                    command += ["--emission-chunk-seconds", "30"]
            else:
                command += ["align.py", "--model", model]
            command += ["--audio", str(references / sample / "audio.wav"),
                        "--lyrics", str(references / sample / "lyrics.txt"), "--output-dir", str(out)]
            print("Running", args.dataset, model, sample, flush=True)
            with (out / "console.log").open("w", encoding="utf-8") as log:
                status = subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT).returncode
            if status:
                failures.append([model, sample, status])
                print("FAILED", model, sample, "see", out / "console.log", flush=True)
        command = [sys.executable, "evaluate.py", "--references", str(references), "--predictions", str(results / model)]
        if any(item[0] == model for item in failures):
            continue
        status = subprocess.run(command, cwd=root).returncode
        if status:
            failures.append([model, "evaluation", status])
    if failures:
        raise SystemExit("Incomplete jobs: " + json.dumps(failures))


if __name__ == "__main__":
    main()
