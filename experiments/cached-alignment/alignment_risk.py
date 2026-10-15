"""Rejected serving experiment: reference annotations were used for model fitting.

AGENTS.md reserves these annotations for evaluation only. Nested folds do not
override that restriction. Preserve the receipts, but do not deploy this model.

Acoustic scores are uncalibrated model outputs, not confidence probabilities.
Feature extraction never reads annotations. References enter only the evaluation
stage to create duration-weighted labels and score held-out artist predictions.
All recordings and lines remain in the coverage denominator.
"""
import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import shutil
import sys
from time import perf_counter
from importlib.metadata import version
import wave
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent / 'online-ctc'))
from local_sync.convert import convert_ctm
from local_sync.lexicon_archive import digest
from timeline import score
from evaluate import validate_reference_text

FEATURES = ['mean_aligned_acoustic_score', 'p10_aligned_acoustic_score',
            'mean_relative_to_song_median', 'p10_relative_to_song_median',
            'within_line_score_std', 'duration_per_word', 'duration_per_character',
            'line_duration', 'log_word_count', 'zero_duration_word_fraction']


def atomic(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def read_scores(path):
    result = {}
    for match in re.finditer(r'(\S+)\s+\[([^\]]*)\]', path.read_text()):
        values = np.fromstring(match[2], sep=' ', dtype=np.float64)
        if match[1] in result or not len(values) or not np.isfinite(values).all():
            raise ValueError('Invalid or duplicate acoustic score vector')
        result[match[1]] = values
    if not result:
        raise ValueError('No aligned per-frame acoustic scores')
    return result


def extract_features(segments, acoustic, duration):
    """Only completed prediction, plain lyric text, audio length and model scores."""
    if abs(len(acoustic) * .03 - duration) > .12:
        raise ValueError('Acoustic frame count differs from completed recording duration')
    median = float(np.median(acoustic))
    features = []
    for segment in segments:
        if not segment['enabled']:
            features.append(None)
            continue
        start, end = segment['start'], segment['end']
        words = segment['words']
        if not words or not 0 <= start < end <= duration + .05:
            raise ValueError('Invalid supported line')
        left, right = int(start / .03), min(len(acoustic), math.ceil(end / .03))
        values = acoustic[left:right]
        if not len(values):
            raise ValueError('Supported line has no acoustic frames')
        mean, p10 = float(values.mean()), float(np.quantile(values, .1))
        chars = sum(sum(c.isalnum() for c in word['word']) for word in words)
        length = end - start
        features.append([mean, p10, mean - median, p10 - median, float(values.std()),
            length / len(words), length / max(1, chars), length, math.log1p(len(words)),
            sum(word['end'] - word['start'] < .001 for word in words) / len(words)])
    return features


@dataclass
class Song:
    id: str
    duration: float
    segments: list
    features: list
    reference: list


def overlap(a, b):
    return max(0., min(a['end'], b['end']) - max(a['start'], b['start']))


def nonsung_exposure(projection, reference, duration):
    union = []
    for line in sorted(reference, key=lambda r: r['start']):
        start, end = max(0., line['start']), min(duration, line['end'])
        if union and start <= union[-1]['end']:
            union[-1]['end'] = max(union[-1]['end'], end)
        else:
            union.append({'start': start, 'end': end})
    predicted = 0.
    for i, event in enumerate(projection):
        if event['line_index'] is None:
            continue
        interval = {'start': event['visible_at'],
                    'end': projection[i + 1]['visible_at'] if i + 1 < len(projection) else duration}
        predicted += max(0., interval['end'] - interval['start'] - sum(overlap(interval, r) for r in union))
    return {'nonsung_seconds': duration - sum(r['end'] - r['start'] for r in union),
            'predicted_nonsung_seconds': predicted}


def fit(songs):
    x, y, weights = [], [], []
    for song in songs:
        for segment, features, reference in zip(song.segments, song.features, song.reference):
            if features is None:
                continue
            length = segment['end'] - segment['start']
            correct = overlap(segment, reference)
            # Split soft exposure correctness into weighted positive/negative
            # examples, including wrong highlights during annotated nonsung time.
            for label, weight in [(1, correct), (0, length - correct)]:
                if weight > 1e-8:
                    x.append(features); y.append(label); weights.append(weight)
    if len(set(y)) != 2:
        raise ValueError('Risk fitting needs both correct and incorrect exposure')
    scaler = StandardScaler().fit(x, sample_weight=weights)
    estimator = LogisticRegression(C=.1, max_iter=1000, tol=1e-7, random_state=0)
    estimator.fit(scaler.transform(x), y, sample_weight=weights)
    return scaler, estimator


def predict(model, songs):
    scaler, estimator = model
    result = {}
    for song in songs:
        result[song.id] = [float(estimator.predict_proba(scaler.transform([features]))[0, 1])
                          if features is not None else 0. for features in song.features]
    return result


def metrics(songs, probabilities=None, threshold=0.):
    reports = []
    for song in songs:
        probabilities_for_song = probabilities[song.id] if probabilities is not None else [1.] * len(song.segments)
        enabled = [s['enabled'] and p >= threshold for s, p in zip(song.segments, probabilities_for_song)]
        boundaries = sorted({0., song.duration, *[min(song.duration, s[k])
            for s, active in zip(song.segments, enabled) if active for k in ['start', 'end']]})
        projection = []
        for t in boundaries:
            active = [i for i, (s, enabled_line) in enumerate(zip(song.segments, enabled))
                      if enabled_line and s['start'] <= t < s['end']]
            projection.append({'model_time': t, 'source_prefix_end': t, 'compute_available_at': t,
                               'visible_at': t, 'line_index': active[-1] if active else None})
        report = score(projection, song.reference, song.duration, 0)
        report.update(nonsung_exposure(projection, song.reference, song.duration))
        reports.append({'id': song.id, **{k: report[k] for k in ['sung_seconds', 'correct_seconds',
            'predicted_sung_seconds', 'unacquired_lines', 'line_count', 'nonsung_seconds', 'predicted_nonsung_seconds']}})
    sung = sum(r['sung_seconds'] for r in reports)
    correct = sum(r['correct_seconds'] for r in reports)
    predicted = sum(r['predicted_sung_seconds'] for r in reports)
    return {'correct_line_coverage': correct / sung, 'accuracy_when_predicting': correct / predicted if predicted else None,
            'sung_seconds': sung, 'correct_seconds': correct, 'predicted_sung_seconds': predicted,
            'unacquired_lines': sum(r['unacquired_lines'] for r in reports),
            'line_count': sum(r['line_count'] for r in reports),
            'predicted_nonsung_seconds': sum(r['predicted_nonsung_seconds'] for r in reports), 'songs': reports}


def out_of_fold(songs, folds):
    predictions, ownership = {}, []
    for fold in range(folds):
        training = [s for i, s in enumerate(songs) if i % folds != fold]
        testing = [s for i, s in enumerate(songs) if i % folds == fold]
        if set(s.id for s in training) & set(s.id for s in testing):
            raise ValueError('Artist group leaked into fitting')
        predictions.update(predict(fit(training), testing))
        ownership.append({'fit': [s.id for s in training], 'test': [s.id for s in testing]})
    return predictions, ownership


def evaluate(directory, output, evaluation_configs, plan_path):
    output.mkdir(parents=True, exist_ok=False)
    source = output / 'source'; source.mkdir()
    for path in [Path(__file__), ROOT / 'local_sync/convert.py', HERE.parent / 'online-ctc/timeline.py', plan_path]:
        shutil.copyfile(path, source / path.name)
    plan = json.loads(plan_path.read_text())
    if plan['features'] != FEATURES:
        raise ValueError('Feature implementation differs from frozen plan')
    run = json.loads((directory / 'run.json').read_text())
    if (run['status'] != 'complete' or digest(directory / 'ctm') != run['ctm_sha256']
            or digest(directory / 'frame-loglikes.txt') != run['frame_acoustic_scores_sha256']):
        raise ValueError('Incomplete or changed acoustic predictions')
    jobs = json.loads((directory / 'config.json').read_text())['jobs']
    rows = [line.split() for line in (directory / 'ctm').read_text().splitlines()]
    acoustic = read_scores(directory / 'frame-loglikes.txt')
    prepared, feature_receipts = [], []
    began = perf_counter()
    # Freeze every feature before opening any reference annotation file.
    for job in sorted(jobs, key=lambda j: j['id']):
        with wave.open(str(ROOT / job['audio']), 'rb') as stream:
            duration = stream.getnframes() / stream.getframerate()
        lines = [s.strip() for s in (ROOT / job['lyrics']).read_text(encoding='utf-8-sig').splitlines() if s.strip()]
        model_lines = [s.strip() for s in (directory / 'inputs' / job['id'] / 'lyrics.txt').read_text(encoding='utf-8').splitlines() if s.strip()]
        selected = [{'word': r[4], 'start': float(r[2]), 'end': float(r[2]) + float(r[3])} for r in rows if r[0] == job['id']]
        alignment = convert_ctm(lines, selected, duration, model_lines=model_lines)
        features = extract_features(alignment['segments'], acoustic[job['id']], duration)
        prepared.append((job, duration, alignment['segments'], features))
        feature_receipts.append({'id': job['id'], 'features': features, 'alignment': alignment})
    atomic(output / 'features.json', {'features': FEATURES, 'mode': 'annotation-free feature extraction', 'songs': feature_receipts})
    feature_seconds = perf_counter() - began
    references = {}
    for path in evaluation_configs:
        for job in json.loads(path.read_text())['jobs']:
            if job['id'] in references:
                raise ValueError('Duplicate evaluation song identity')
            references[job['id']] = ROOT / job['reference']
    songs = []
    for job, duration, segments, features in prepared:
        reference = json.loads(references[job['id']].read_text())
        validate_reference_text(reference, [s['text'] for s in segments])
        songs.append(Song(job['id'], duration, segments, features, reference))
    baseline = metrics(songs)
    outer_predictions, thresholds, folds = {}, {}, []
    for fold in range(4):
        training = [s for i, s in enumerate(songs) if i % 4 != fold]
        testing = [s for i, s in enumerate(songs) if i % 4 == fold]
        inner, ownership = out_of_fold(training, 3)
        candidates = []
        for threshold in plan['threshold_grid']:
            report = metrics(training, inner, threshold)
            candidates.append({'threshold': threshold, **{k: report[k] for k in ['correct_line_coverage', 'accuracy_when_predicting']}})
        passing = [c for c in candidates if c['accuracy_when_predicting'] is not None
                   and c['accuracy_when_predicting'] >= plan['inner_precision_target']]
        threshold = max(passing, key=lambda c: c['correct_line_coverage'])['threshold'] if passing else 1.01
        predictions = predict(fit(training), testing)
        outer_predictions.update(predictions)
        thresholds.update({s.id: threshold for s in testing})
        folds.append({'fold': fold, 'fit_songs': [s.id for s in training], 'test_songs': [s.id for s in testing],
                      'inner_folds': ownership, 'threshold_candidates': candidates, 'threshold': threshold,
                      'test': metrics(testing, predictions, threshold)})
    # Song-specific outer thresholds cannot be collapsed into one retrospective
    # threshold: apply each fold's already-selected decision to its own test songs.
    decisions = {s.id: [float(p >= thresholds[s.id]) for p in outer_predictions[s.id]] for s in songs}
    gated = metrics(songs, decisions, .5)
    gate = plan['integration_gate']
    accepted = (gated['accuracy_when_predicting'] is not None
                and gated['accuracy_when_predicting'] >= gate['accuracy_when_predicting']
                and gated['correct_line_coverage'] >= gate['correct_line_coverage']
                and gated['accuracy_when_predicting'] > baseline['accuracy_when_predicting'])
    rng = np.random.default_rng(42)
    changes = []
    for _ in range(2000):
        chosen = rng.integers(0, len(songs), len(songs))
        values = []
        for report in [baseline, gated]:
            selected = [report['songs'][i] for i in chosen]
            correct = sum(r['correct_seconds'] for r in selected)
            values.append((correct / sum(r['sung_seconds'] for r in selected),
                           correct / sum(r['predicted_sung_seconds'] for r in selected)))
        changes.append([values[1][0] - values[0][0], values[1][1] - values[0][1]])
    uncertainty = {'mode': 'descriptive paired artist bootstrap; 2000 resamples; seed42; inspected data',
                   'coverage_change_95_percentile_interval': np.quantile(changes, [.025, .975], axis=0)[:, 0].tolist(),
                   'precision_change_95_percentile_interval': np.quantile(changes, [.025, .975], axis=0)[:, 1].tolist()}
    # A serving model is fit only after nested test predictions are frozen. Its
    # threshold comes from group-out-of-fold predictions, never in-sample scores.
    final_oof, final_ownership = out_of_fold(songs, 4)
    final_candidates = []
    for threshold in plan['threshold_grid']:
        report = metrics(songs, final_oof, threshold)
        if report['accuracy_when_predicting'] is not None and report['accuracy_when_predicting'] >= plan['inner_precision_target']:
            final_candidates.append((report['correct_line_coverage'], threshold))
    final_threshold = max(final_candidates)[1] if final_candidates else 1.01
    scaler, estimator = fit(songs)
    atomic(output / 'risk-model.json', {'schema': 1, 'features': FEATURES, 'threshold': final_threshold,
        'feature_mean': scaler.mean_.tolist(), 'feature_scale': scaler.scale_.tolist(),
        'coefficients': estimator.coef_[0].tolist(), 'intercept': float(estimator.intercept_[0]),
        'mode': 'experimental completed-recording exposure-risk model; inspected Jamendo artist groups',
        'passes_nested_regression_gate': accepted, 'training_song_ids': [s.id for s in songs],
        'plan_sha256': digest(plan_path), 'feature_file_sha256': digest(output / 'features.json'),
        'calibration': {'method': 'four artist-group out-of-fold threshold selection', 'folds': final_ownership},
        'libraries': {name: version(name) for name in ['scikit-learn', 'numpy']}})
    result = {'mode': 'nested artist-group risk evaluation on inspected regression data; ideal cached clock; not live or first-listen',
        'baseline': baseline, 'gated': gated, 'folds': folds, 'passes_frozen_integration_gate': accepted,
        'paired_artist_bootstrap': uncertainty, 'serving_model_sha256': digest(output / 'risk-model.json'),
        'feature_extraction_seconds': feature_seconds, 'evaluation_seconds': perf_counter() - began,
        'predictions': outer_predictions, 'thresholds': thresholds,
        'source_sha256': {p.name: digest(p) for p in source.iterdir()},
        'input_run_sha256': digest(directory / 'run.json'), 'features_sha256': digest(output / 'features.json'),
        'reference_sha256': {s.id: digest(references[s.id]) for s in songs}}
    atomic(output / 'evaluation.json', result)
    print(json.dumps({'baseline': {k: baseline[k] for k in ['correct_line_coverage', 'accuracy_when_predicting', 'unacquired_lines']},
                      'gated': {k: gated[k] for k in ['correct_line_coverage', 'accuracy_when_predicting', 'unacquired_lines']},
                      'passes_frozen_integration_gate': accepted}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['directory', 'output', 'plan']:
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--evaluation-configs', type=Path, nargs='+', required=True)
    args = parser.parse_args()
    evaluate(args.directory, args.output, args.evaluation_configs, args.plan)
