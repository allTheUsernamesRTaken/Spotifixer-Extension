"""Small sequential CPU sweep on two already-inspected development songs."""
from dataclasses import asdict
import argparse
import itertools
import json
from pathlib import Path
from decode import decode, evaluate_directory, atomic_json, HERE
from tracker import Config

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["mms", "w2v", "singing"], required=True)
    p.add_argument("--cache-suffix", default="v2")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = []
    for bonus, deletion in itertools.product([0., 1., 2., 3., 5.], [100., 3.]):
        config = Config(token_bonus=bonus, deletion_cost=deletion, margin=1)
        for song in ["jam01", "jam02"]:
            cache = HERE / f"results/acoustic-{args.model}-{song}-{args.cache_suffix}"
            inputs = HERE.parent / f"lyrics-alignment/input/jamendo/{song}"
            output = args.output / f"{song}-b{bonus}-d{deletion}"
            if not output.exists():
                decode(cache, inputs / "lyrics.txt", output, config)
            evaluation = evaluate_directory(output, inputs / "reference.json")
            row = {"song": song, "config": asdict(config), "output": str(output), **{k:evaluation[k] for k in
                ["correct_line_coverage", "accuracy_when_predicting", "sung_abstention_rate", "unacquired_lines", "real_time_factor", "sung_seconds", "correct_seconds"]}}
            rows.append(row)
            print(json.dumps(row), flush=True)
            atomic_json(args.output / "summary.json", rows)
