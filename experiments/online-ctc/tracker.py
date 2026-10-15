"""Open-ended CTC Viterbi filtering of supplied plain lyrics, without references.

Unlike full forced alignment the terminal state is free, and no backtrace into
future frames can change a delivered line prediction. Scores are not calibrated.
"""
from dataclasses import dataclass, asdict
import re
import numpy as np


@dataclass(frozen=True)
class Config:
    blank_bias: float = 0.0
    margin: float = 1.0
    hold_seconds: float = 1.2
    evidence_probability: float = 0.3
    garbage_penalty: float = 100.0
    token_bonus: float = 0.0
    deletion_cost: float = 100.0

    def as_dict(self):
        return asdict(self)


class Tracker:
    def __init__(self, lines, labels, config=Config()):
        self.config = config
        dictionary = {label: i for i, label in enumerate(labels)}
        self.tokens, self.line_for_token = [], []
        self.line_starts = []
        mms = "|" not in dictionary
        for index, line in enumerate(lines):
            words = re.findall(r"[a-z]+(?:'[a-z]+)*", line.lower().replace("’", "'"))
            text = "".join(re.sub("[^a-z]", "", word) for word in words) if mms else "|".join(words).upper()
            if not text:
                raise ValueError(f"No supported English text on line {index}")
            if not mms and self.tokens:
                self.tokens.append(dictionary["|"])
                self.line_for_token.append(index - 1)
            self.line_starts.append(len(self.tokens))
            self.tokens.extend(dictionary[char] for char in text)
            self.line_for_token.extend([index] * len(text))
        if not self.tokens:
            raise ValueError("Empty lyrics")
        self.tokens = np.array(self.tokens)
        self.labels = np.zeros(2 * len(self.tokens) + 1, dtype=np.int64)
        self.labels[1::2] = self.tokens
        # A blank following a character keeps that character's line.
        self.line_for_state = np.r_[-1, np.repeat(self.line_for_token, 2)]
        self.skip = np.zeros(len(self.labels), dtype=bool)
        self.skip[3::2] = self.tokens[1:] != self.tokens[:-1]
        self.scores = np.full(len(self.labels), -np.inf)
        self.scores[0] = 0.0
        self.line_count = len(lines)
        self.last_evidence = -np.inf
        self.endpoint = 0.0
        self.last_frame_time = -1.0
        self.boundaries = {}
        self.last_line = None

    def accept(self, log_probs, times, endpoint, collect_timeline=False):
        if endpoint <= self.endpoint or len(log_probs) != len(times):
            raise ValueError("Nonmonotonic update or frame/time mismatch")
        if len(times) and (times[0] <= self.last_frame_time or times[-1] > endpoint
                           or not np.isfinite(log_probs).all() or not np.isfinite(times).all()
                           or (np.diff(times) <= 0).any()):
            raise ValueError("Frames must be finite, newly received and chronological")
        timeline = []
        for frame, time in zip(log_probs, times):
            stay = self.scores
            # Optional text deletions permit pronunciation/transcription mismatch.
            # A prefix maximum computes all earlier-token candidates in O(N).
            if self.config.deletion_cost < 100:
                index = np.arange(len(stay)) * .5
                closure = np.maximum.accumulate(stay + index * self.config.deletion_cost) - index * self.config.deletion_cost
                stay = np.maximum(stay, closure)
            advance = np.r_[-np.inf, stay[:-1]]
            jump = np.r_[-np.inf, -np.inf, stay[:-2]]
            jump[~self.skip] = -np.inf
            advance[1::2] += self.config.token_bonus
            jump[1::2] += self.config.token_bonus
            emission = frame[self.labels].copy()
            emission[::2] = np.maximum(emission[::2] + self.config.blank_bias,
                                       float(frame.max()) - self.config.garbage_penalty)
            self.scores = np.maximum(np.maximum(stay, advance), jump) + emission
            self.scores -= self.scores.max()
            state = int(self.scores.argmax())
            label = self.labels[state]
            if label and np.exp(frame[label]) >= self.config.evidence_probability:
                self.last_evidence = float(time)
            line = int(self.line_for_state[state])
            if line >= 0 and line != self.last_line:
                self.boundaries.setdefault(line, float(time))
                self.last_line = line
            if collect_timeline:
                timeline.append({"model_time": float(time), **self.predict(float(time), float(time))})
        self.endpoint = endpoint
        if len(times):
            self.last_frame_time = float(times[-1])
        prediction = self.predict(self.last_frame_time, endpoint)
        if collect_timeline:
            prediction["timeline"] = timeline
        return prediction

    def predict(self, acoustic_time, endpoint):
        line_scores = np.full(self.line_count + 1, -np.inf)
        np.maximum.at(line_scores, self.line_for_state + 1, self.scores)
        best = int(line_scores.argmax())
        runner = np.max(np.delete(line_scores, best))
        margin = min(1e6, float(line_scores[best] - runner))
        recent = acoustic_time - self.last_evidence <= self.config.hold_seconds
        line = best - 1 if best > 0 and margin >= self.config.margin and recent else None
        return {"line_index": line, "reason": "ctc_match" if line is not None else "uncertain_ctc",
                "alignment_score": margin, "lexical_support": None, "boundary": self.boundaries.get(line),
                "revisions": [], "best_line": best - 1, "evidence_age": min(1e6, endpoint - self.last_evidence)}
