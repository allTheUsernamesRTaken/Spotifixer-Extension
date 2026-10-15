"""One command: audio + plain lyrics -> predictions -> independent evaluation -> replay."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

from batch import run_batch
from recovery import HERE, atomic_json
from report import generate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    default = HERE.parent / "lyrics-alignment/input/csd/en017a"
    parser.add_argument("--audio", type=Path, default=default / "audio.wav")
    parser.add_argument("--lyrics", type=Path, default=default / "lyrics.txt")
    parser.add_argument("--references", type=Path, default=default / "reference.json",
                        help="Used exclusively by the evaluator, never passed to the model worker")
    parser.add_argument("--window", type=int, default=20)
    parser.add_argument("--output", type=Path, default=HERE / "results/reproduction")
    parser.add_argument("--deadline", help="Optional absolute ISO deadline; defaults to two hours from launch")
    args = parser.parse_args()
    output = args.output.resolve()
    config = {"split": "user-supplied / CSD smoke default", "jobs": [{"id": "recording", "window": args.window,
              "audio": str(args.audio.resolve()), "lyrics": str(args.lyrics.resolve()),
              "reference": str(args.references.resolve()), "title": f"Local recording · {args.window} s window",
              "provenance": "User-supplied audio/lyrics/references; default CSD by Choi et al. (2020), CC BY-NC-SA 4.0"}]}
    atomic_json(output / "config.json", config)
    deadline = datetime.fromisoformat(args.deadline) if args.deadline else datetime.now(timezone.utc) + timedelta(hours=2)
    manifest = run_batch(output / "config.json", output, deadline.timestamp())
    generate(output)
    if manifest["status"] != "complete":
        raise SystemExit(1)
