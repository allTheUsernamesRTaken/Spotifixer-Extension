"""Fetch the exact singing-model sources/checkpoints used in this experiment."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
REPOS = {
    "sofa": ("https://github.com/qiuqiao/SOFA.git", "9549c6a86d16019c817eefe4bb8183405da524cc"),
    "stars": ("https://github.com/gwx314/STARS.git", "f0e43e96cfe953f71a6cf9efd8b908b2c9d7e167"),
}
SOFA_RELEASE = "https://github.com/spicytigermeat/SOFA-Models/releases/download/v0.0.5/"
STARS_RELEASE = "https://huggingface.co/verstar/STARS/resolve/main/"
FILES = {
    ".models/sofa/tgm_sofa_v005.ckpt": SOFA_RELEASE + "tgm_sofa_v005.ckpt",
    ".models/sofa/tgm_sofa_dict.txt": SOFA_RELEASE + "tgm_sofa_dict.txt",
    ".tools/vendor/stars/checkpoints/stars_bilingual/model_ckpt_steps_300000.ckpt":
        STARS_RELEASE + "stars_chinese_english_bilingual/model_ckpt_steps_300000.ckpt",
    ".tools/vendor/stars/checkpoints/rmvpe/model.pt": STARS_RELEASE + "rmvpe/model.pt",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--autolyrix", action="store_true", help="Also fetch/extract the ~4 GB archive (~14 GB extracted)")
    parser.add_argument("--inventory-only", action="store_true", help="Hash installed files without fetching or changing repositories")
    args = parser.parse_args()
    inventory = {"repositories": {}, "files": []}
    expected_path = ROOT / "specialist_inventory.json"
    previous = json.loads(expected_path.read_text()) if expected_path.exists() else {}
    expected_hashes = {item["path"]: item["sha256"] for item in previous.get("files", [])}
    for name, (url, commit) in REPOS.items():
        folder = ROOT / ".tools/vendor" / name
        if not folder.exists() and not args.inventory_only:
            subprocess.run(["git", "clone", "--no-checkout", url, str(folder)], check=True)
            subprocess.run(["git", "-C", str(folder), "checkout", "--detach", commit], check=True)
        actual = subprocess.check_output(["git", "-C", str(folder), "rev-parse", "HEAD"], text=True).strip()
        if actual != commit:
            raise ValueError(f"{name}: expected {commit}, found {actual}; preserve local changes and use the tested revision")
        inventory["repositories"][name] = {"url": url, "commit": actual}
    files = dict(FILES)
    archive = ROOT / ".tools/NUSAutoLyrixAlign.zip"
    if args.autolyrix and not args.inventory_only:
        if not archive.exists():
            subprocess.run([sys.executable, "-m", "gdown", "1zJdhPr9SzTVRXIaiZ7eF_QKN0PT2sbIW", "-O", str(archive)], check=True)
        vendor = (ROOT / ".tools/vendor").resolve()
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.infolist():
                # Exclude bundled commercial example audio and unrelated Kaldi examples.
                if "/egs/" in member.filename or "/example/" in member.filename or member.is_dir():
                    continue
                target = (vendor / member.filename).resolve()
                if not target.is_relative_to(vendor):
                    raise ValueError("Unsafe archive member: " + member.filename)
                if target.exists() and target.stat().st_size == member.file_size:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(member) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
    if archive.exists():
        files[".tools/NUSAutoLyrixAlign.zip"] = "https://drive.google.com/file/d/1zJdhPr9SzTVRXIaiZ7eF_QKN0PT2sbIW/view"
    demucs = ".models/torchhub/checkpoints/955717e8-8726e21a.th"
    if (ROOT / demucs).exists():
        files[demucs] = "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th"
    for relative, url in files.items():
        path = ROOT / relative
        if not path.exists() and not args.inventory_only:
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(path.suffix + ".partial")
            urllib.request.urlretrieve(url, partial)
            partial.replace(path)
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if relative in expected_hashes and digest != expected_hashes[relative]:
            raise ValueError("Checkpoint hash mismatch: " + relative)
        inventory["files"].append({"path": relative, "url": url, "bytes": path.stat().st_size, "sha256": digest})
        print(relative, digest, flush=True)
    expected_path.write_text(json.dumps(inventory, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
