"""Small durable JSON/checkpoint helpers; no model or reference imports."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def append_event(path, event):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps({"at": utc_now(), **event}, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def code_hash():
    # The replay template and evaluator are included: changes invalidate cached runs.
    names = ("engine.py", "run_song.py", "evaluate.py", "batch.py", "recovery.py",
             "report.py", "replay.html", "reproduce.py", "summarize.py",
             "overnight_batch.py", "prepare_evaluation.py")
    return object_hash({name: sha256(HERE / name) for name in names})


@contextmanager
def process_lock(path):
    """OS releases the exclusive lock on exit/crash; the file can safely remain."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def checkpoint(next_action, **updates):
    path = ROOT / "docs/overnight/STATE.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    state.update(updates, next_action=next_action, last_updated_at=utc_now())
    atomic_json(path, state)
    with (ROOT / "docs/overnight/RUN_LOG.md").open("a", encoding="utf-8") as handle:
        handle.write(f"\n## {utc_now()}\n\n- {next_action}\n")
    return state
