"""Fetch one pinned public singing checkpoint and its author's vocabulary.

No repository code is imported. Weight loading uses PyTorch weights_only.
Author says DALI singing adaptation; exact pretraining overlap remains unknown.
"""
import hashlib
import json
from pathlib import Path
import urllib.request

HERE = Path(__file__).resolve().parent
DEST = HERE / ".models/singing"
MODEL_REVISION = "b78973e50eff425b5d00acae97103fd89e7fabe3"
CODE_REVISION = "e3b845e9dd401772ac8d80fc606e5d7d58b5811a"
FILES = [
    ("config.json", f"https://huggingface.co/mikezzb/wav2vec2-base-singing/resolve/{MODEL_REVISION}/config.json", None),
    ("preprocessor_config.json", f"https://huggingface.co/mikezzb/wav2vec2-base-singing/resolve/{MODEL_REVISION}/preprocessor_config.json", None),
    ("vocab.json", f"https://raw.githubusercontent.com/mikezzb/lyrics-sync/{CODE_REVISION}/vocab.json", None),
    ("pytorch_model.bin", f"https://huggingface.co/mikezzb/wav2vec2-base-singing/resolve/{MODEL_REVISION}/pytorch_model.bin", "750a6754d5dc0262695479a5f0d9526534ec3e743c6a7483400ad95d41fe2f82"),
]


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    receipts = []
    total_downloaded = 0
    for name, url, expected in FILES:
        path = DEST / name
        if not path.exists():
            temporary = path.with_suffix(path.suffix + ".partial")
            with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as handle:
                while block := response.read(1024 * 1024):
                    total_downloaded += len(block)
                    if total_downloaded > 400 * 1024**2:
                        raise ValueError("Unexpected download size")
                    handle.write(block)
            temporary.replace(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected and digest != expected:
            raise ValueError(f"Checkpoint hash mismatch: {name}")
        receipts.append({"file": name, "url": url, "sha256": digest, "bytes": path.stat().st_size})
    inventory = {"model": "mikezzb/wav2vec2-base-singing", "model_revision": MODEL_REVISION,
                 "vocabulary_repository": "mikezzb/lyrics-sync", "code_revision": CODE_REVISION,
                 "license": "Apache-2.0", "training": "Author's repository describes DALI vocal-stem adaptation; overlap unknown",
                 "downloaded_bytes_this_invocation": total_downloaded, "files": receipts}
    (HERE / "singing_inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    print(json.dumps(inventory), flush=True)
