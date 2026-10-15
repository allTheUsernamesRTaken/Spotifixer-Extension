"""Bounded serial local experiment queue, atomic manifests and hash-checked resume."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import time
import shutil

from engine import Config, audio_info
from evaluate import evaluate_directory
from recovery import HERE, append_event, atomic_json, code_hash, object_hash, process_lock, sha256, utc_now


@contextmanager
def keep_awake():
    """Process-scoped Windows idle-sleep inhibition, released on exit."""
    inhibit = None
    active = False
    if os.name == "nt":
        import ctypes
        inhibit = ctypes.windll.kernel32.SetThreadExecutionState
        inhibit.argtypes = [ctypes.c_uint32]
        inhibit.restype = ctypes.c_uint32
        active = bool(inhibit(0x80000001))  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    try:
        yield active
    finally:
        if active:
            inhibit(0x80000000)


def terminate_owned(child):
    if child.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    else:
        child.kill()
    child.wait(timeout=10)


def wait_bounded(child, stop_at):
    # Windows process-wait timeouts can omit suspended-host time. Recheck UTC
    # after every bounded wait so resume cannot silently extend the job budget.
    while True:
        if time.time() >= stop_at:
            terminate_owned(child)
            raise TimeoutError("UTC worker runtime budget exhausted")
        try:
            return child.wait(timeout=min(1.0, max(0.01, stop_at - time.time())))
        except subprocess.TimeoutExpired:
            continue


def validate_config(config):
    ids = [job["id"] for job in config["jobs"]]
    if not ids or len(ids) != len(set(ids)) or any(not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", item) for item in ids):
        raise ValueError("Queue requires unique safe song IDs")
    for job in config["jobs"]:
        Config(window_seconds=job["window"])
        for key in ("audio", "lyrics", "reference"):
            if not Path(job[key]).is_file():
                raise ValueError(f"Missing {key} file for {job['id']}")


def snapshot_source(digest):
    snapshot = HERE / "results/source-snapshots" / digest
    snapshot.mkdir(parents=True, exist_ok=True)
    for path in HERE.iterdir():
        if path.suffix in (".py", ".html", ".md"):
            shutil.copy2(path, snapshot / path.name)
    atomic_json(snapshot / "manifest.json", {"code_hash": digest,
                "files": {p.name: sha256(p) for p in snapshot.iterdir() if p.is_file() and p.name != "manifest.json"}})
    return str(snapshot)


def identity(job):
    return {"code_hash": code_hash(), "config_hash": object_hash(Config(window_seconds=job["window"]).as_dict()),
            "input_hashes": {key: sha256(job[key]) for key in ("audio", "lyrics", "reference")},
            "checkpoint_sha256": sha256(HERE.parent / "lyrics-alignment/.models/base.en.pt")}


def valid_completed(output, expected):
    try:
        run = json.loads((output / "run.json").read_text(encoding="utf-8"))
        receipt = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
        return (run["status"] == "complete" and receipt["identity"] == expected
                and receipt["events_sha256"] == run["events_sha256"] == sha256(output / "events.jsonl")
                and receipt["run_sha256"] == sha256(output / "run.json")
                and receipt["evaluation_sha256"] == sha256(output / "evaluation.json"))
    except (OSError, KeyError, ValueError):
        return False


def run_batch(config_path, output, deadline, max_job_seconds=1200):
    output.mkdir(parents=True, exist_ok=True)
    with process_lock(HERE / "results/gpu.lock"), process_lock(output / "batch.lock"), keep_awake() as awake:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        validate_config(config)
        manifest_path = output / "manifest.json"
        manifest = {"id": output.name, "status": "running", "command": sys.argv,
                    "working_directory": str(Path.cwd()), "pid": os.getpid(), "started_at": utc_now(),
                    "deadline": datetime.fromtimestamp(deadline, timezone.utc).isoformat(),
                    "code_hash": code_hash(), "config_hash": sha256(config_path), "config": config,
                    "jobs": [], "stdout_path": str(output / "batch.stdout.log"),
                    "stderr_path": str(output / "batch.stderr.log")}
        manifest["temporary_idle_sleep_inhibition"] = awake
        manifest["source_snapshot"] = snapshot_source(manifest["code_hash"])
        atomic_json(manifest_path, manifest)
        for job in config["jobs"]:
            destination = output / job["id"]
            expected = identity(job)
            entry = {"id": job["id"], "identity": expected, "status": "pending", "output": str(destination)}
            manifest["jobs"].append(entry)
            if expected["code_hash"] != manifest["code_hash"]:
                entry["status"] = "source_changed_not_started"
                atomic_json(manifest_path, manifest)
                continue
            if valid_completed(destination, expected):
                entry["status"] = "reused"
                atomic_json(manifest_path, manifest)
                continue
            remaining = deadline - time.time()
            if remaining <= 1800:
                entry["status"] = "deadline_not_started"
                atomic_json(manifest_path, manifest)
                continue
            if destination.exists() and any(destination.iterdir()):
                # Preserve interrupted/mismatched artifacts rather than overwriting evidence.
                archive = destination.with_name(destination.name + f".previous-{time.time_ns()}")
                destination.rename(archive)
                entry["archived_previous"] = str(archive)
            destination.mkdir(parents=True, exist_ok=True)
            command = [sys.executable, str(HERE / "run_song.py"), "--audio", job["audio"],
                       "--lyrics", job["lyrics"], "--output", str(destination), "--window", str(job["window"]),
                       "--deadline-epoch", str(deadline)]
            entry.update(status="running", command=command, started_at=utc_now(),
                         stdout_path=str(destination / "stdout.log"), stderr_path=str(destination / "stderr.log"))
            append_event(output / "experiment.jsonl", {"action": "launch_intent", **entry})
            with (destination / "stdout.log").open("w") as stdout, (destination / "stderr.log").open("w") as stderr:
                child = subprocess.Popen(command, cwd=HERE.parents[1], stdout=stdout, stderr=stderr)
                entry["pid"] = child.pid
                atomic_json(manifest_path, manifest)
                try:
                    exit_code = wait_bounded(child, min(time.time() + max_job_seconds, deadline - 60))
                    entry.update(exit_code=exit_code, status="complete" if exit_code == 0 else "failed")
                except TimeoutError:
                    entry.update(exit_code=child.returncode, status="timed_out")
            if not (destination / "run.json").exists():
                atomic_json(destination / "run.json", {"status": entry["status"], "audio": job["audio"],
                            "lyrics": job["lyrics"], "audio_info": audio_info(job["audio"])})
            if not (destination / "events.jsonl").exists():
                (destination / "events.jsonl").write_text("", encoding="utf-8")
            if entry["status"] != "complete":
                failed_run = json.loads((destination / "run.json").read_text(encoding="utf-8"))
                failed_run["status"] = entry["status"]
                atomic_json(destination / "run.json", failed_run)
            try:
                evaluation = evaluate_directory(destination, Path(job["reference"]))
                entry["correct_line_coverage"] = evaluation["correct_line_coverage"]
                if entry["status"] == "complete":
                    atomic_json(destination / "receipt.json", {"identity": expected,
                                "events_sha256": sha256(destination / "events.jsonl"),
                                "run_sha256": sha256(destination / "run.json"),
                                "evaluation_sha256": sha256(destination / "evaluation.json")})
            except Exception as exc:
                entry.update(status="evaluation_failed", evaluation_error=f"{type(exc).__name__}: {exc}")
            entry["finished_at"] = utc_now()
            atomic_json(manifest_path, manifest)
            append_event(output / "experiment.jsonl", {"action": "finished", **entry})
            print(json.dumps({"job": job["id"], "status": entry["status"],
                              "coverage": entry.get("correct_line_coverage")}), flush=True)
        manifest.update(status="complete" if all(j["status"] in ("complete", "reused") for j in manifest["jobs"]) else "partial",
                        finished_at=utc_now())
        atomic_json(manifest_path, manifest)
        return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deadline", required=True, help="ISO 8601 absolute UTC deadline")
    parser.add_argument("--max-job-seconds", type=int, default=1200)
    args = parser.parse_args()
    deadline = datetime.fromisoformat(args.deadline).timestamp()
    manifest = run_batch(args.config, args.output.resolve(), deadline, args.max_job_seconds)
    if manifest["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
