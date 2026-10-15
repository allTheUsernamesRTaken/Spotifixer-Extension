"""Fixed serial overnight pipeline. No agent/API calls, tuning loop, or services."""
import argparse
import json
import os
from pathlib import Path
import sys

from batch import run_batch
from recovery import HERE, ROOT, atomic_json, code_hash, process_lock, sha256, utc_now
from report import generate
from summarize import freeze, pool


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deadline", required=True)
    args = parser.parse_args()
    from datetime import datetime
    deadline = datetime.fromisoformat(args.deadline).timestamp()
    state = json.loads((ROOT / "docs/overnight/STATE.json").read_text())
    if deadline > datetime.fromisoformat(state["deadline"]).timestamp():
        raise ValueError("Cannot extend the original overnight deadline")
    root = HERE / "results"
    with process_lock(root / "overnight.lock"):
        path = root / "pipeline.json"
        status = {"id": "overnight-final", "status": "running", "pid": os.getpid(),
                  "started_at": utc_now(), "deadline": args.deadline, "code_hash": code_hash(),
                  "command": sys.argv, "working_directory": str(Path.cwd()),
                  "stdout_path": str(root / "pipeline.stdout.log"), "stderr_path": str(root / "pipeline.stderr.log")}
        try:
            status["stage"] = "development"
            atomic_json(path, status)
            development = root / "development-final"
            manifest = run_batch(HERE / "configs/development.json", development, deadline)
            generate(development)
            if manifest["status"] != "complete":
                raise RuntimeError("Development incomplete; fixed evaluation will not start")
            frozen_path = HERE / "configs/frozen.json"
            if frozen_path.exists():
                frozen = json.loads(frozen_path.read_text())
                if (frozen["code_hash"] != code_hash()
                        or frozen["evaluation_selection_sha256"] != sha256(HERE / "configs/evaluation-selection.json")
                        or frozen["rule_sha256"] != sha256(HERE / "configs/selection-rule.json")):
                    raise RuntimeError("Frozen configuration mismatch; refusing post-evaluation changes")
            else:
                frozen = freeze(development)
            status.update(stage="evaluation", selected_window_seconds=frozen["selected_window_seconds"],
                          frozen_config_sha256=sha256(frozen_path))
            atomic_json(path, status)
            evaluation = root / "evaluation"
            manifest = run_batch(HERE / "configs/evaluation.json", evaluation, deadline)
            generate(evaluation)
            evidence = {"generated_at": utc_now(), "pipeline_code_hash": code_hash(),
                        "analysis_code_sha256": sha256(HERE / "summarize.py"), "frozen": frozen,
                        "development": [pool(development, window) for window in (10, 20, 30)],
                        "evaluation": pool(evaluation),
                        "evaluation_manifest_sha256": sha256(evaluation / "manifest.json")}
            atomic_json(HERE / "benchmark_summary.json", evidence)
            status.update(status="complete" if manifest["status"] == "complete" else "partial", stage="finished")
        except Exception as exc:
            status.update(status="partial", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            status["updated_at"] = utc_now()
            atomic_json(path, status)


if __name__ == "__main__":
    main()
