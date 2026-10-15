"""Evaluate a frozen independent-alignment agreement rule on cached playback.

No reference annotation enters the decision. The entire gated prediction file is
saved before evaluation opens reference files. This is inspected regression data.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import wave
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent / 'online-ctc'))
from timeline import score
from evaluate import validate_reference_text
from local_sync.lexicon_archive import digest


def agreement(primary, comparator, maximum_gap=1.):
    if comparator is not None and (len(primary) != len(comparator)
            or any(p['text'] != q['text'] for p, q in zip(primary, comparator))):
        raise ValueError('Comparator changed supplied lyric lines')
    result = []
    for i, p in enumerate(primary):
        q = comparator[i] if comparator is not None else None
        supported = p['enabled'] and q is not None and q.get('enabled', True)
        gap = max(0., p['start'] - q['end'], q['start'] - p['end']) if supported else None
        result.append({**p, 'enabled': supported and gap <= maximum_gap,
            'agreement_gap_seconds': gap,
            'reason': p.get('reason') if not p['enabled'] else None if supported and gap <= maximum_gap
                      else 'independent_alignment_disagrees'})
    return result


def measure(segments, reference, duration):
    boundaries = sorted({0., duration, *[min(duration, s[k]) for s in segments
                         if s['enabled'] for k in ['start', 'end']]})
    events = []
    for t in boundaries:
        active = [i for i, s in enumerate(segments) if s['enabled'] and s['start'] <= t < s['end']]
        events.append({'model_time': t, 'source_prefix_end': t, 'compute_available_at': t,
                       'visible_at': t, 'line_index': active[-1] if active else None})
    report = score(events, reference, duration, 0)
    report['mode'] = 'ideal cached playback; completed recording; inspected regression data'
    return report


def aggregate(reports):
    sung = sum(r['sung_seconds'] for r in reports)
    correct = sum(r['correct_seconds'] for r in reports)
    predicted = sum(r['predicted_sung_seconds'] for r in reports)
    return {'correct_line_coverage': correct / sung, 'accuracy_when_predicting': correct / predicted if predicted else None,
            'sung_seconds': sung, 'correct_seconds': correct, 'predicted_sung_seconds': predicted,
            'line_count': sum(r['line_count'] for r in reports), 'unacquired_lines': sum(r['unacquired_lines'] for r in reports),
            'songs': reports}


def run(primary_dirs, comparator, plan_path, output):
    output.mkdir(parents=True, exist_ok=False)
    (output / 'source').mkdir()
    for p in [Path(__file__), plan_path, HERE.parent / 'online-ctc/timeline.py']:
        shutil.copyfile(p, output / 'source' / p.name)
    plan = json.loads(plan_path.read_text())
    comparator_run = json.loads((comparator / 'run.json').read_text())
    if comparator_run['status'] != 'complete':
        raise ValueError('Comparator batch incomplete; preserve all selected songs')
    selected = []
    for directory in primary_dirs:
        config = json.loads((directory / 'config.json').read_text())
        for job in config['jobs']:
            primary_path = directory / 'normalized-v2' / job['id'] / 'alignment.json'
            primary = json.loads(primary_path.read_text())['segments']
            other = comparator / job['id']
            receipt = json.loads((other / 'run.json').read_text())
            expected_audio = digest(ROOT / job['audio'])
            if receipt['audio_sha256'] != expected_audio or receipt['lyrics_sha256'] != digest(ROOT / job['lyrics']):
                raise ValueError('Comparator used different recording or lyric text')
            if receipt['status'] == 'complete':
                if digest(other / 'alignment.json') != receipt['alignment_sha256']:
                    raise ValueError('Comparator prediction changed')
                q = json.loads((other / 'alignment.json').read_text())['segments']
            else:
                q = None
            gated = agreement(primary, q, plan['maximum_disjoint_gap_seconds'])
            prediction = output / (job['id'] + '.json')
            prediction.write_text(json.dumps({'segments': gated, 'mode': 'annotation-free agreement decisions',
                'primary_sha256': digest(primary_path), 'comparator_sha256': receipt.get('alignment_sha256')}, indent=2))
            with wave.open(str(ROOT / job['audio'])) as stream:
                duration = stream.getnframes() / stream.getframerate()
            selected.append((job, primary, gated, duration))
    # Only after every selected prediction is frozen do references enter.
    before, after = [], []
    for job, primary, gated, duration in selected:
        reference = json.loads((ROOT / job['reference']).read_text())
        validate_reference_text(reference, [s['text'] for s in primary])
        for destination, segments in [(before, primary), (after, gated)]:
            destination.append({'id': job['id'], **measure(segments, reference, duration)})
    baseline, candidate = aggregate(before), aggregate(after)
    gate = plan['integration_gate']
    passed = (candidate['accuracy_when_predicting'] is not None
        and candidate['accuracy_when_predicting'] >= gate['accuracy_when_predicting']
        and candidate['correct_line_coverage'] >= gate['correct_line_coverage']
        and candidate['accuracy_when_predicting'] > baseline['accuracy_when_predicting'])
    result = {'mode': 'annotation-free frozen agreement gate; completed-recording ideal replay; regression data',
        'baseline': baseline, 'candidate': candidate, 'passes_frozen_gate': passed,
        'comparator_total_seconds': comparator_run['total_seconds'],
        'comparator_shared_load_seconds': comparator_run['shared_model_load_seconds'],
        'comparator_gpu_peak_bytes': max(s.get('peak_gpu_allocated_bytes', 0) for s in comparator_run['songs']),
        'comparator_failures': comparator_run['failed_songs'],
        'plan_sha256': digest(plan_path), 'comparator_run_sha256': digest(comparator / 'run.json'),
        'evaluator_sha256': digest(Path(__file__))}
    (output / 'evaluation.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'baseline': {k: baseline[k] for k in ['correct_line_coverage', 'accuracy_when_predicting', 'unacquired_lines']},
        'candidate': {k: candidate[k] for k in ['correct_line_coverage', 'accuracy_when_predicting', 'unacquired_lines']},
        'passes_frozen_gate': passed, 'comparator_total_seconds': result['comparator_total_seconds']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primary-dirs', type=Path, nargs='+', required=True)
    for name in ['comparator', 'plan', 'output']:
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    run(args.primary_dirs, args.comparator, args.plan, args.output)
