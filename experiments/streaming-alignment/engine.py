"""Causal one-second PCM input and a lexical position tracker.

This module accepts plain lyric strings and received samples only. It has no
reference-file argument or evaluator import. Matching scores are not probabilities.
"""
from dataclasses import dataclass, asdict
import math
import re
import wave

import numpy as np
from scipy.signal import resample_poly

RATE = 16000


def tokens(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", text.lower().replace("’", "'"))


@dataclass(frozen=True)
class Config:
    window_seconds: int = 20
    stride_seconds: int = 2
    max_word_age_seconds: float = 3.0
    minimum_matches: int = 2
    minimum_support: float = 0.5
    silence_rms: float = 0.003
    seed: int = 0

    def __post_init__(self):
        if self.window_seconds not in (10, 20, 30) or self.stride_seconds != 2:
            raise ValueError("Fixed benchmark supports 10/20/30 s windows and 2 s stride")

    def as_dict(self):
        return asdict(self)


def audio_info(path):
    with wave.open(str(path), "rb") as stream:
        if stream.getsampwidth() != 2 or stream.getcomptype() != "NONE":
            raise ValueError("Input must be uncompressed PCM16 WAV")
        return {"duration_seconds": stream.getnframes() / stream.getframerate(),
                "sample_rate": stream.getframerate(), "channels": stream.getnchannels(),
                "frames": stream.getnframes()}


def packets(path):
    """Read and resample one received second at a time, with no future lookahead.

    Each packet is independently zero-padded by resample_poly at its edges. This
    avoids full-track resampling leaking future samples across a prefix boundary;
    it differs slightly from a continuous production resampler at packet edges.
    """
    audio_info(path)
    with wave.open(str(path), "rb") as source:
        native_rate, channels = source.getframerate(), source.getnchannels()
        divisor = math.gcd(RATE, native_rate)
        endpoint = 0.0
        while raw := source.readframes(native_rate):
            values = np.frombuffer(raw, dtype="<i2").reshape(-1, channels)
            mono = values.astype(np.float32).mean(axis=1) / 32768
            endpoint += len(mono) / native_rate
            received = resample_poly(mono, RATE // divisor, native_rate // divisor)
            yield endpoint, np.asarray(received, dtype=np.float32)


class ReceivedWindow:
    def __init__(self, seconds):
        self.capacity = seconds * RATE
        self.audio = np.empty(0, dtype=np.float32)
        self.endpoint = 0.0

    def accept(self, endpoint, pcm):
        if endpoint <= self.endpoint or abs(len(pcm) / RATE - (endpoint - self.endpoint)) > 1 / RATE:
            raise ValueError("Noncontiguous packet")
        self.audio = np.concatenate((self.audio, pcm))[-self.capacity:]
        self.endpoint = endpoint

    def snapshot(self):
        # Decoder gets its own array containing exclusively received PCM.
        return self.endpoint - len(self.audio) / RATE, self.audio.copy()


class PositionTracker:
    """Local sequence alignment with prior token/time anchors for repeated lyrics."""
    def __init__(self, lines, config):
        self.config = config
        self.lyric_tokens, self.line_for_token = [], []
        for index, line in enumerate(lines):
            words = tokens(line)
            if not words:
                raise ValueError(f"Lyric line {index} has no English tokens")
            self.lyric_tokens.extend(words)
            self.line_for_token.extend([index] * len(words))
        if not lines:
            raise ValueError("Empty lyrics")
        self.anchors = []
        self.cursor = None
        self.boundaries = {}

    def select(self, observed, endpoint):
        # observed = [{text, start, end}]; times were inferred from received audio.
        words = [{**word, "token": token} for word in observed for token in tokens(word["text"])
                 if 0 <= word["start"] <= word["end"] <= endpoint + 1 / RATE]
        fresh = [i for i, word in enumerate(words)
                 if endpoint - word["end"] <= self.config.max_word_age_seconds]
        abstain = {"line_index": None, "reason": "no_recent_lexical_evidence",
                   "lexical_support": None, "alignment_score": None, "boundary": None, "revisions": []}
        if not fresh:
            return abstain
        m, n = len(words), len(self.lyric_tokens)
        scores = np.zeros((m + 1, n + 1))
        directions = np.zeros((m + 1, n + 1), dtype=np.uint8)
        for i, word in enumerate(words, 1):
            nearby = [token for token, end in self.anchors if abs(end - word["end"]) < 0.45]
            for j, token in enumerate(self.lyric_tokens, 1):
                match = word["token"] == token
                anchor = (3.0 if j - 1 in nearby else -3.0) if match and nearby else 0.0
                options = (0.0, scores[i - 1, j - 1] + (2.0 + anchor if match else -1.2),
                           scores[i - 1, j] - 1.0, scores[i, j - 1] - 1.0)
                direction = max(range(4), key=options.__getitem__)
                scores[i, j], directions[i, j] = options[direction], direction
        candidates = []
        for i0 in fresh:
            i = i0 + 1
            for j in range(1, n + 1):
                if words[i0]["token"] != self.lyric_tokens[j - 1] or directions[i, j] != 1:
                    continue
                # Prefer continuity weakly when acoustic/lexical evidence ties.
                distance = abs((j - 1) - self.cursor) if self.cursor is not None else j - 1
                candidates.append((scores[i, j] - 0.025 * distance, i, j))
        if not candidates:
            return abstain
        ranked, i, j = max(candidates, key=lambda x: (x[0], x[1], -x[2]))
        score = float(scores[i, j])
        matched = []
        end_observation = i - 1
        while i > 0 and j > 0 and directions[i, j]:
            direction = directions[i, j]
            if direction == 1:
                if words[i - 1]["token"] == self.lyric_tokens[j - 1]:
                    matched.append((i - 1, j - 1))
                i, j = i - 1, j - 1
            elif direction == 2:
                i -= 1
            else:
                j -= 1
        matched.reverse()
        recent_matches = [(a, b) for a, b in matched if a >= max(0, end_observation - 5)]
        support = len(recent_matches) / min(end_observation + 1, 6)
        if len(matched) < self.config.minimum_matches or support < self.config.minimum_support:
            return {**abstain, "reason": "weak_lexical_match", "lexical_support": support,
                    "alignment_score": score}
        last_word, token_index = matched[-1]
        line_index = self.line_for_token[token_index]
        line_matches = [(a, b) for a, b in matched if self.line_for_token[b] == line_index]
        first_token = self.line_for_token.index(line_index)
        first_match = next((a for a, b in line_matches if b == first_token), None)
        boundary = words[first_match]["start"] if first_match is not None else None
        revisions = []
        if boundary is not None:
            previous = self.boundaries.get(line_index)
            if previous is not None and abs(previous - boundary) > 0.02:
                revisions.append({"line_index": line_index, "previous_start": previous,
                                  "revised_start": boundary})
            self.boundaries[line_index] = boundary
        self.cursor = token_index
        self.anchors = [(b, words[a]["end"]) for a, b in matched]
        return {"line_index": line_index, "reason": "lexical_match", "lexical_support": support,
                "alignment_score": score, "boundary": boundary, "revisions": revisions,
                "last_matched_word_end": words[last_word]["end"], "token_index": token_index}
