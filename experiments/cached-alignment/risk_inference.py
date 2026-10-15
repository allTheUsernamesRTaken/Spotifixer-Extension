"""Rejected serving candidate; preserved for auditing the evaluation-only breach.

This experimental implementation estimates line display correctness from acoustic
scores and durations. It is not ASR confidence or a first-listen predictor.
"""
import json
import math
from pathlib import Path
import re
import statistics

FEATURES = ['mean_aligned_acoustic_score', 'p10_aligned_acoustic_score',
            'mean_relative_to_song_median', 'p10_relative_to_song_median',
            'within_line_score_std', 'duration_per_word', 'duration_per_character',
            'line_duration', 'log_word_count', 'zero_duration_word_fraction']


def read_scores(path):
    if Path(path).stat().st_size > 64 * 1024**2:
        raise ValueError('Acoustic score file exceeds the local limit')
    result = {}
    for match in re.finditer(r'(\S+)\s+\[([^\]]*)\]', Path(path).read_text()):
        values = [float(s) for s in match[2].split()]
        if match[1] in result or not values or not all(math.isfinite(v) for v in values):
            raise ValueError('Invalid or duplicate acoustic score vector')
        result[match[1]] = values
    if not result:
        raise ValueError('No aligned per-frame acoustic scores')
    return result


def quantile(values, fraction):
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    left = math.floor(index)
    right = min(len(ordered) - 1, left + 1)
    return ordered[left] + (ordered[right] - ordered[left]) * (index - left)


def extract_features(segments, acoustic, duration):
    if not acoustic or abs(len(acoustic) * .03 - duration) > .12 or not all(math.isfinite(v) for v in acoustic):
        raise ValueError('Acoustic frames differ from completed recording duration')
    median = statistics.median(acoustic)
    features = []
    for segment in segments:
        if not segment['enabled']:
            features.append(None)
            continue
        start, end = segment['start'], segment['end']
        words = segment['words']
        if not words or not 0 <= start < end <= duration + .05:
            raise ValueError('Invalid supported line')
        values = acoustic[int(start / .03):min(len(acoustic), math.ceil(end / .03))]
        if not values:
            raise ValueError('Supported line has no acoustic frames')
        mean, p10 = statistics.fmean(values), quantile(values, .1)
        chars = sum(sum(c.isalnum() for c in word['word']) for word in words)
        length = end - start
        features.append([mean, p10, mean - median, p10 - median, statistics.pstdev(values),
            length / len(words), length / max(1, chars), length, math.log1p(len(words)),
            sum(word['end'] - word['start'] < .001 for word in words) / len(words)])
    return features


class RiskModel:
    def __init__(self, path):
        self.profile = json.loads(Path(path).read_text())
        p = self.profile
        if p.get('schema') != 1 or p.get('features') != FEATURES or p.get('passes_nested_regression_gate') is not True:
            raise ValueError('Unsupported or unverified alignment risk profile')
        for name in ['feature_mean', 'feature_scale', 'coefficients']:
            if len(p[name]) != len(FEATURES) or not all(type(v) in (int, float) and math.isfinite(v) for v in p[name]):
                raise ValueError('Invalid alignment risk coefficients')
        if (not all(v > 0 for v in p['feature_scale']) or not math.isfinite(p['intercept'])
                or not math.isfinite(p['threshold']) or not 0 <= p['threshold'] <= 1.01):
            raise ValueError('Invalid alignment risk decision rule')

    def probability(self, features):
        p = self.profile
        if len(features) != len(FEATURES) or not all(math.isfinite(v) for v in features):
            raise ValueError('Invalid alignment risk features')
        z = p['intercept'] + sum(c * (v - mean) / scale for c, v, mean, scale in
            zip(p['coefficients'], features, p['feature_mean'], p['feature_scale']))
        return 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))

    def apply(self, segments, acoustic, duration):
        features = extract_features(segments, acoustic, duration)
        result, decisions = [], []
        for index, (segment, values) in enumerate(zip(segments, features)):
            probability = self.probability(values) if values is not None else None
            enabled = segment['enabled'] and probability >= self.profile['threshold']
            result.append({**segment, 'enabled': enabled,
                           'risk_score': probability, 'reason': segment.get('reason')
                           if enabled or not segment['enabled'] else 'uncertain_alignment'})
            decisions.append({'line_index': index, 'score': probability, 'enabled': enabled})
        return result, decisions
