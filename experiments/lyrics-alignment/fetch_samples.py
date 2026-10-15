"""Fetch three CSD singing examples and reference line timings using ZIP range reads."""

import csv
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile


RECORD = "https://zenodo.org/api/records/4785016"
SAMPLES = ("en001a", "en007a", "en017a")
OUTPUT = Path(__file__).parent / "input" / "csd"


def request(url, headers=None):
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=60)


class RangeReader(io.RawIOBase):
    """Read only selected ZIP entries instead of downloading the 1.85 GB archive."""

    def __init__(self, url, length):
        self.url, self.length, self.position = url, length, 0

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        origins = {0: 0, 1: self.position, 2: self.length}
        position = origins[whence] + offset
        if not 0 <= position <= self.length:
            raise ValueError("ZIP seek outside archive")
        self.position = position
        return position

    def read(self, size=-1):
        size = min(self.length - self.position, size if size >= 0 else self.length)
        if size <= 0:
            return b""
        end = self.position + size - 1
        expected = f"bytes {self.position}-{end}/{self.length}"
        with request(self.url, {"Range": f"bytes={self.position}-{end}"}) as response:
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise RuntimeError("Server did not return the requested ZIP byte range")
            data = response.read()
        if len(data) != size:
            raise RuntimeError("Incomplete ZIP range response")
        self.position += size
        return data


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with request(RECORD) as response:
        record = json.load(response)
    source = next(file for file in record["files"] if file["key"] == "CSD.zip")
    manifest = {
        "dataset": "Children's Song Dataset (CSD)",
        "creators": "Choi, S.; Kim, W.; Park, S.; Yong, S.; Nam, J. (2020), KAIST",
        "record": "https://zenodo.org/records/4785016",
        "license": record["metadata"]["license"]["id"],
        "license_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
        "archive_checksum": source["checksum"],
        "samples": [],
    }
    with zipfile.ZipFile(RangeReader(source["links"]["self"], source["size"])) as archive:
        metadata = json.loads(archive.read("CSD/english/metadata.json"))
        for sample in SAMPLES:
            directory = OUTPUT / sample
            directory.mkdir(exist_ok=True)
            files = {}
            for folder, name in (("wav", "audio.wav"), ("lyric", "lyrics.txt"),
                                 ("txt", "phonemes.txt"), ("csv", "notes.csv")):
                suffix = ".wav" if folder == "wav" else ".csv" if folder == "csv" else ".txt"
                data = archive.read(f"CSD/english/{folder}/{sample}{suffix}")
                (directory / name).write_bytes(data)
                files[name] = hashlib.sha256(data).hexdigest()

            lyrics = [line.strip() for line in (directory / "lyrics.txt").read_text().splitlines() if line.strip()]
            phonemes = [line.split() for line in (directory / "phonemes.txt").read_text().splitlines() if line.strip()]
            with (directory / "notes.csv").open(newline="") as handle:
                notes = list(csv.DictReader(handle))
            flattened = [syllable for line in phonemes for syllable in line]
            if len(lyrics) != len(phonemes) or flattened != [note["syllable"] for note in notes]:
                raise RuntimeError(f"{sample}: annotations do not map directly to lyric lines")
            index, references = 0, []
            for text, syllables in zip(lyrics, phonemes):
                references.append({"text": text, "start": float(notes[index]["start"]),
                                   "end": float(notes[index + len(syllables) - 1]["end"])})
                index += len(syllables)
            (directory / "reference.json").write_text(json.dumps(references, indent=2), encoding="utf-8")
            manifest["samples"].append({"id": sample, **metadata[sample], "sha256": files})
            print(f"Fetched {sample}: {metadata[sample]['songname']} ({len(references)} lines)", flush=True)
    (OUTPUT / "sources.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Samples and source attribution: {OUTPUT.resolve()}")


if __name__ == "__main__":
    main()
