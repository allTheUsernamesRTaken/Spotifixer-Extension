"""Narrow, metadata-first reader for the DALI annotation ZIP archive.

Pickle is executable serialization. This module accepts only the globals needed
by observed DALI files and never uses the project's ordinary DALI loader.
Metadata mode still has to decode pickle opcodes, including annotation values,
but the stub discards that annotation tree during BUILD and emits metadata only.
"""

from __future__ import annotations

import argparse
import codecs
import gzip
import hashlib
import json
import math
import os
import pickle
import re
import zipfile
from pathlib import Path
from typing import Any, Iterator

import numpy as np


_MEMBER_RE = re.compile(r"^annot_tismir/([0-9a-fA-F]{32})\.gz$")
_ALLOWED_SPLITS = {"train", "dev"}
_MAX_MEMBER_BYTES = 16 * 1024 * 1024
_MAX_GZIP_BYTES = 64 * 1024 * 1024


def _json_scalar(value: Any) -> str | int | float | bool | None:
    """Keep only simple JSON metadata; do not stringify arbitrary objects."""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    return None


def _safe_info(info: Any) -> dict[str, Any]:
    """Project only documented catalog fields from the DALI ``info`` map."""
    if not isinstance(info, dict):
        return {}

    out: dict[str, Any] = {}
    for key in ("id", "artist", "title", "dataset_version", "ground-truth"):
        if key in info:
            out[key] = _json_scalar(info[key])

    audio = info.get("audio")
    if isinstance(audio, dict):
        out["audio"] = {
            "url": _json_scalar(audio.get("url")),
            "working": _json_scalar(audio.get("working")),
        }
    else:
        out["audio"] = {"url": None, "working": None}

    metadata = info.get("metadata")
    out["language"] = (
        _json_scalar(metadata.get("language")) if isinstance(metadata, dict) else None
    )

    scores = info.get("scores")
    out["scores"] = {
        "NCC": _json_scalar(scores.get("NCC")) if isinstance(scores, dict) else None,
        "manual": _json_scalar(scores.get("manual")) if isinstance(scores, dict) else None,
    }
    return out


class _AnnotationStub:
    """Safe replacement for DALI.Annotations.Annotations during unpickling."""

    _metadata_only = True

    def __setstate__(self, state: Any) -> None:
        # The pickle VM has decoded `state` before BUILD calls us. In metadata
        # mode keep only projected info; never attach `annotations` or `errors`.
        if not isinstance(state, dict):
            raise pickle.UnpicklingError("Unexpected DALI annotation object state")
        self.info = _safe_info(state.get("info"))
        if not self._metadata_only:
            annotations = state.get("annotations")
            if not isinstance(annotations, dict):
                raise pickle.UnpicklingError("Missing annotation data")
            self.annotations = annotations


class _RestrictedDaliUnpickler(pickle.Unpickler):
    """Permit only the small global set observed in DALI_v2.0 members."""

    def __init__(self, file: Any, *, metadata_only: bool):
        super().__init__(file)
        self._metadata_only = metadata_only

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) == ("DALI.Annotations", "Annotations"):
            if self._metadata_only:
                return _AnnotationStub
            return type("_AnnotationStubFull", (_AnnotationStub,), {"_metadata_only": False})
        if (module, name) == ("numpy.core.multiarray", "scalar"):
            return np.core.multiarray.scalar
        if (module, name) == ("numpy", "dtype"):
            return np.dtype
        if (module, name) == ("_codecs", "encode"):
            return codecs.encode
        raise pickle.UnpicklingError(f"Blocked pickle global: {module}.{name}")


def _load_member(
    archive: zipfile.ZipFile,
    member: zipfile.ZipInfo,
    *,
    metadata_only: bool,
) -> Any:
    if member.file_size > _MAX_MEMBER_BYTES:
        raise ValueError(f"ZIP member too large: {member.filename}")
    with archive.open(member, "r") as raw, gzip.GzipFile(fileobj=raw, mode="rb") as gz:
        # A gzip bomb bound is enforced by limiting the bytes the pickle VM can
        # consume. The remaining single-byte read detects overflow.
        limited = _LimitedReader(gz, _MAX_GZIP_BYTES)
        result = _RestrictedDaliUnpickler(limited, metadata_only=metadata_only).load()
        if limited.read(1):
            raise ValueError(f"Gzip payload exceeds limit: {member.filename}")
    return result


class _LimitedReader:
    def __init__(self, source: Any, limit: int):
        self.source = source
        self.remaining = limit

    def read(self, size: int = -1) -> bytes:
        if size < 0 or size > self.remaining:
            size = self.remaining + (1 if self.remaining == 0 else 0)
        data = self.source.read(size)
        self.remaining -= len(data)
        if self.remaining < 0:
            raise ValueError("Gzip payload exceeds limit")
        return data

    def readline(self, size: int = -1) -> bytes:
        if size < 0 or size > self.remaining:
            size = self.remaining + (1 if self.remaining == 0 else 0)
        data = self.source.readline(size)
        self.remaining -= len(data)
        if self.remaining < 0:
            raise ValueError("Gzip payload exceeds limit")
        return data


def _member_sha256(archive: zipfile.ZipFile, member: zipfile.ZipInfo) -> str:
    digest = hashlib.sha256()
    with archive.open(member, "r") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iter_metadata(archive_path: str | os.PathLike[str]) -> Iterator[dict[str, Any]]:
    """Yield one JSON-safe metadata row per annotation member, one at a time."""
    with zipfile.ZipFile(archive_path, "r") as archive:
        for member in archive.infolist():
            match = _MEMBER_RE.fullmatch(member.filename)
            if not match:
                continue
            record_id = match.group(1).lower()
            annotation = _load_member(archive, member, metadata_only=True)
            info = annotation.info
            yield {
                "id": info.get("id") or record_id,
                "artist": info.get("artist"),
                "title": info.get("title"),
                "language": info.get("language"),
                "audio": info.get("audio", {"url": None, "working": None}),
                "scores": info.get("scores", {"NCC": None, "manual": None}),
                "dataset_version": info.get("dataset_version"),
                "ground-truth": info.get("ground-truth"),
                "zip_member": member.filename,
                "zip_crc32": f"{member.CRC:08x}",
                "zip_member_sha256": _member_sha256(archive, member),
            }
            # Release the stub and all temporary decoded values before moving on.
            del annotation, info


def load_training_annotation(
    archive_path: str | os.PathLike[str],
    record_id: str,
    *,
    allowed_ids: set[str] | frozenset[str],
    split: str,
) -> Any:
    """Load one annotation object only for an explicit train/dev allowlist.

    There is intentionally no evaluation/test escape hatch: held-out references
    must not be loaded through this helper.
    """
    if split not in _ALLOWED_SPLITS:
        raise ValueError("Annotation loading is limited to split='train' or split='dev'")
    normalized = record_id.lower()
    if normalized not in {item.lower() for item in allowed_ids}:
        raise PermissionError(f"DALI ID is not in the supplied {split} allowlist")
    with zipfile.ZipFile(archive_path, "r") as archive:
        member_name = f"annot_tismir/{normalized}.gz"
        try:
            member = archive.getinfo(member_name)
        except KeyError as exc:
            raise KeyError(f"DALI annotation not found: {normalized}") from exc
        if not _MEMBER_RE.fullmatch(member.filename):
            raise ValueError("Unexpected DALI archive member name")
        return _load_member(archive, member, metadata_only=False)


def write_catalog(archive_path: str | os.PathLike[str], output_path: str | os.PathLike[str]) -> int:
    """Write metadata-only JSON catalog; caller controls output location."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with destination.open("w", encoding="utf-8", newline="\n") as out:
        out.write("{\"source_archive\": ")
        out.write(json.dumps(os.fspath(archive_path), ensure_ascii=False))
        out.write(", \"records\": [\n")
        first = True
        for row in iter_metadata(archive_path):
            if not first:
                out.write(",\n")
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            first = False
            count += 1
        out.write("\n]}\n")
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    metadata = subparsers.add_parser("metadata", help="write a metadata-only JSON catalog")
    metadata.add_argument("--archive", required=True)
    metadata.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    count = write_catalog(args.archive, args.output)
    print(f"Wrote {count} metadata rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
