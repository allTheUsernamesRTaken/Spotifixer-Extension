"""Original DALI lines, real audio windows, and length-grouped padded batches."""
import json
import math
import random
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset, Sampler, DataLoader

SAMPLE_RATE = 16000
LABELS = ["<blank>", "'"] + list("abcdefghijklmnopqrstuvwxyz") + ["|"]
HOP, SEGMENT, RIGHT, REDUCTION = 160, 16, 4, 4


def canonical(text):
    text = unicodedata.normalize("NFKD", text.replace("’", "'").replace("`", "'"))
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    if re.search(r"\d|[^\x00-\x7f]", text):
        raise ValueError("unsupported_digit_or_non_latin_text")
    return "|".join(re.findall(r"[a-z]+(?:'[a-z]+)*", text))


def intervals(annotation, duration):
    """Keep supplied times; reject malformed songs and unsupported individual lines."""
    if annotation["type"] != "horizontal":
        raise ValueError("unsupported_annotation_orientation")
    raw, words = annotation["annot"]["lines"], annotation["annot"]["words"]
    if not raw or not words:
        raise ValueError("missing_original_lyrics")
    lines, previous = [], 0.0
    for index, line in enumerate(raw):
        start, end = map(float, line["time"])
        if not all(math.isfinite(v) for v in (start, end)) or not 0 <= start < end <= duration + .01:
            raise ValueError("invalid_original_line_clock")
        if start < previous - .01:
            raise ValueError("overlapping_original_lines")
        lines.append(dict(index=index, start=start, end=end, text=line["text"]))
        previous = end
    grouped = [[] for _ in lines]
    for word in words:
        index = int(word["index"])
        if not 0 <= index < len(lines):
            raise ValueError("invalid_word_line_index")
        start, end = map(float, word["time"])
        if not all(math.isfinite(v) for v in (start, end)) or not 0 <= start < end <= duration + .01:
            raise ValueError("invalid_original_word_clock")
        if start < lines[index]["start"] - .01 or end > lines[index]["end"] + .01:
            raise ValueError("word_outside_original_line")
        grouped[index].append(word)
    accepted, rejected = [], Counter()
    for line, line_words in zip(lines, grouped):
        try:
            text = canonical(line["text"])
            if text != canonical(" ".join(w["text"] for w in line_words)):
                raise ValueError("word_line_text_disagreement")
            if not text:
                raise ValueError("empty_lyric_target")
            if not .5 <= line["end"] - line["start"] <= 16:
                raise ValueError("line_duration_outside_0.5_to_16_seconds")
        except ValueError as error:
            rejected[str(error)] += 1
            continue
        i = line["index"]
        left = max(0., line["start"] - .12, lines[i-1]["end"] if i else 0.)
        right = min(duration, line["end"] + .12, lines[i+1]["start"] if i+1 < len(lines) else duration)
        accepted.append({**line, "left": math.ceil(left * SAMPLE_RATE),
                         "right": math.floor(right * SAMPLE_RATE), "canonical_text": text})
    return accepted, dict(rejected)


def training_window(line, samples, prime_seconds=8.):
    """Preserve the global 160 ms block phase and use actual right-hand audio."""
    if not 0 <= prime_seconds <= 8:
        raise ValueError("Expected 0–8 seconds of prefix audio")
    block = SEGMENT * HOP
    start = max(0, math.ceil((line["left"] - round(prime_seconds * SAMPLE_RATE)) / block) * block)
    first = max(0, math.ceil((line["left"] - start - 240) / 640))
    last = math.ceil((line["right"] - start - 240) / 640)
    target = line["canonical_text"]
    minimum = len(target) + sum(a == b for a, b in zip(target, target[1:]))
    if last <= first or last - first < minimum:
        raise ValueError("insufficient_40ms_ctc_frames")
    main = math.ceil(last / 4) * SEGMENT
    end = start + (main + RIGHT - 1) * HOP + 200
    if end > samples:
        raise ValueError("insufficient_real_right_context")
    return dict(start=start, end=end, first=first, last=last, main_frames=main)


def read_manifest(path):
    # Windows may briefly deny an open while the downloader replaces this file.
    for attempt in range(20):
        try:
            manifest = json.loads(Path(path).read_text(encoding="utf-8-sig"))
            break
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(.1)
    if any(row["split"] not in ("train", "dev") for row in manifest["songs"]):
        raise PermissionError("Training manifest must contain train/dev only")
    return manifest


class LineDataset(Dataset):
    def __init__(self, manifest, root, split, prime_seconds=8., selection=None):
        if split not in ("train", "dev"):
            raise PermissionError("Test references are sealed")
        self.root = Path(root).resolve()
        self.rows, self.rejected = [], Counter()
        self.songs = [s for s in manifest["songs"] if s["split"] == split and s["status"] == "ready"]
        selected = {tuple(x) for x in selection} if selection is not None else None
        for song in self.songs:
            for line in song["lines"]:
                if selected is not None and (song["id"], line["index"]) not in selected:
                    continue
                try:
                    window = training_window(line, song["samples"], prime_seconds)
                except ValueError as error:
                    self.rejected[str(error)] += 1
                    continue
                self.rows.append({**line, **window, "id": song["id"], "audio": song["audio"],
                                  "song_samples": song["samples"]})
        if selected is not None and selected != {(r["id"], r["index"]) for r in self.rows}:
            raise ValueError("Requested diagnostic lines are missing or ineligible")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = (self.root / row["audio"]).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Audio path escapes dataset root")
        with sf.SoundFile(path) as audio:
            if (audio.samplerate, audio.channels, len(audio)) != (SAMPLE_RATE, 1, row["song_samples"]):
                raise ValueError("Audio sample clock changed")
            audio.seek(row["start"])
            pcm = audio.read(row["end"] - row["start"], dtype="float32")
        if len(pcm) != row["end"] - row["start"] or not np.isfinite(pcm).all():
            raise ValueError("Invalid/truncated audio window")
        return {"pcm": torch.from_numpy(pcm), "targets": torch.tensor(
                    [LABELS.index(c) for c in row["canonical_text"]], dtype=torch.long), "row": row}


def collate(examples):
    pcm = torch.nn.utils.rnn.pad_sequence([e["pcm"] for e in examples], batch_first=True)
    rows = [e["row"] for e in examples]
    return dict(pcm=pcm, targets=torch.cat([e["targets"] for e in examples]),
                target_lengths=torch.tensor([len(e["targets"]) for e in examples]),
                main_frames=torch.tensor([r["main_frames"] for r in rows]),
                first=torch.tensor([r["first"] for r in rows]),
                lengths=torch.tensor([r["last"] - r["first"] for r in rows]), rows=rows,
                input_samples=sum(len(e["pcm"]) for e in examples),
                padded_samples=pcm.numel())


class LengthBatchSampler(Sampler):
    """Shuffle buckets, then nearby lengths: every example appears once per epoch."""
    def __init__(self, dataset, batch_size, seed, shuffle=True, bucket_batches=32):
        self.lengths = [r["end"] - r["start"] for r in dataset.rows]
        self.batch_size, self.seed, self.shuffle = batch_size, seed, shuffle
        self.bucket_size, self.epoch = batch_size * bucket_batches, 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self.lengths)))
        if self.shuffle:
            rng.shuffle(indices)
        batches = []
        for left in range(0, len(indices), self.bucket_size):
            bucket = sorted(indices[left:left+self.bucket_size], key=self.lengths.__getitem__)
            batches.extend(bucket[i:i+self.batch_size] for i in range(0, len(bucket), self.batch_size))
        if self.shuffle:
            rng.shuffle(batches)
        yield from batches

    def __len__(self):
        return math.ceil(len(self.lengths) / self.batch_size)


def make_loader(dataset, config, seed, shuffle=True):
    sampler = LengthBatchSampler(dataset, config["batch_size"], seed, shuffle)
    workers = config["workers"]
    kwargs = dict(dataset=dataset, batch_sampler=sampler, collate_fn=collate,
                  num_workers=workers, pin_memory=config.get("pin_memory", True),
                  generator=torch.Generator().manual_seed(seed))
    if workers:
        kwargs.update(persistent_workers=True, prefetch_factor=2)
    return DataLoader(**kwargs)
