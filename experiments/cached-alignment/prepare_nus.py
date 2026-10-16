"""Prepare a bounded, local completed-recording benchmark for the legacy aligner.

The alignment subprocess receives audio and lyrics paths only. The supplied
config retains evaluation references for a later independent evaluator.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "streaming-alignment"))
sys.path.insert(0, str(HERE.parent / "lyrics-alignment"))
from align import configure_ffmpeg
from recovery import atomic_json, sha256, process_lock, utc_now


def linux_path(path):
    path = Path(path).resolve().as_posix()
    if len(path) < 3 or path[1:3] != ":/":
        raise ValueError("Expected local Windows drive path")
    return "/mnt/" + path[0].lower() + path[2:]


def run(config_path, output, deadline):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=False)
    source = output / "source"
    source.mkdir()
    for name in ("prepare_nus.py", "nus_data.py", "run_nus.sh"):
        shutil.copyfile(HERE / name, source / name)
    shutil.copyfile(config_path, output / "config.json")
    manifest, receipts = [], []
    for job in config["jobs"]:
        name = job["id"]
        if not name.isalnum():
            raise ValueError("Alphanumeric utterance ID required")
        directory = output / "inputs" / name
        directory.mkdir(parents=True)
        audio, lyrics = ROOT / job["audio"], ROOT / job["lyrics"]
        subprocess.run([configure_ffmpeg(), "-hide_banner", "-loglevel", "error", "-i", str(audio),
                        "-ar", "16000", "-ac", "1", str(directory / "audio.wav")], check=True)
        (directory / "lyrics.txt").write_text(lyrics.read_text(encoding="utf-8-sig"), encoding="utf-8", newline="\n")
        manifest.append("\t".join([name, linux_path(directory / "audio.wav"), linux_path(directory / "lyrics.txt")]))
        receipts.append({"id": name, "audio_sha256": sha256(audio), "lyrics_sha256": sha256(lyrics),
                         "prepared_audio_sha256": sha256(directory / "audio.wav")})
    (output / "manifest.tsv").write_text("\n".join(manifest) + "\n", encoding="utf-8", newline="\n")
    remaining = int(deadline - datetime.now(timezone.utc).timestamp())
    if remaining < 120:
        raise TimeoutError("Too little work-period time for a new alignment")
    command = ["wsl", "-d", "Ubuntu-24.04", "--", "timeout", "--signal=TERM", "--kill-after=15s",
               str(min(remaining, 1800)), "bash", linux_path(source / "run_nus.sh"),
               linux_path(HERE.parent / "lyrics-alignment/.tools/vendor/NUSAutoLyrixAlign"),
               linux_path(output), linux_path(HERE/'results/legacy-linux.lock')]
    run_meta = {"status": "running", "started_at": utc_now(), "pid": __import__('os').getpid(),
                "command": command, "inputs": receipts, "config_sha256": sha256(config_path),
                "mode": "offline completed recording; no first-listen claim", "deadline_epoch": deadline}
    atomic_json(output / "run.json", run_meta)
    start = perf_counter()
    with (output / "worker.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    run_meta.update(finished_at=utc_now(), pipeline_seconds=perf_counter()-start,
                    status="complete" if result.returncode == 0 else "failed", exit_code=result.returncode)
    if result.returncode == 0:
        run_meta["ctm_sha256"] = sha256(output / "ctm")
    atomic_json(output / "run.json", run_meta)
    print(json.dumps(run_meta), flush=True)
    if result.returncode:
        raise RuntimeError(f"Legacy aligner failed; inspect {output / 'worker.log'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--deadline", type=float, required=True)
    a = p.parse_args()
    with process_lock(HERE / "results/legacy.lock"):
        run(a.config, a.output.resolve(), a.deadline)
