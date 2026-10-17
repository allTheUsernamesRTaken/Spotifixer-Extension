"""Freeze the preregistered original-vocal pilot decision from its receipts."""
import argparse
import json
from pathlib import Path
from data import atomic_json, sha256


def review(directory, output):
    runpath = directory / 'run.json'
    run = json.loads(runpath.read_text(encoding='utf-8'))
    if run['status'] != 'checkpointed_budget_stop' or run['step'] != 500 or run['stop_reason'] != 'review':
        raise ValueError('Expected the terminal 500-update review checkpoint')
    if sha256(directory / 'latest.pt') != run['latest_sha256']:
        raise ValueError('Terminal checkpoint changed')
    if [row['step'] for row in run['history']] != list(range(0, 501, 100)):
        raise ValueError('Missing/duplicate planned validation')
    initial = run['history'][0]['validation']
    curve = []
    for row in run['history']:
        score = row['validation']
        clean_delta = score['voiced_phone_accuracy'] - initial['voiced_phone_accuracy']
        noisy_delta = score['noisy_voiced_phone_accuracy'] - initial['noisy_voiced_phone_accuracy']
        curve.append({'step': row['step'], 'clean_accuracy': score['voiced_phone_accuracy'],
                      'noisy_accuracy': score['noisy_voiced_phone_accuracy'],
                      'clean_delta_pp': 100 * clean_delta, 'noisy_delta_pp': 100 * noisy_delta,
                      'retains_clean_within_1pp': clean_delta >= -.01,
                      'noisy_improves_at_least_3pp': noisy_delta >= .03,
                      'source_vocal_L1': score['source_vocal_L1'],
                      'weak_sung_vocal_L1': score['weak_positive_vocal_L1'],
                      'weak_sung_raw_mixture_L1': score['weak_positive_input_L1'],
                      'weak_gap_voice_false_rate': score['weak_negative_voice_false_rate'],
                      'weak_sung_voice_miss_rate': score['weak_positive_voice_miss_rate']})
    passed = any(row['retains_clean_within_1pp'] and row['noisy_improves_at_least_3pp'] for row in curve[1:])
    report = {'schema': 1, 'source': str(runpath), 'source_sha256': sha256(runpath),
              'latest_sha256': run['latest_sha256'], 'best_sha256': sha256(directory / 'best.pt'),
              'source_snapshot_sha256': {p.name: sha256(p) for p in sorted((directory / 'source').glob('*.py'))},
              'updates': run['step'], 'elapsed_seconds': run['elapsed_seconds'],
              'peak_gpu_bytes': run['peak_gpu_bytes'], 'curve': curve, 'gate_passed': passed,
              'decision': 'eligible_for_planned_continuation' if passed else 'hold_no_coefficient_sweep',
              'limits': ['Synthetic noisy NUS diagnostic; singer-disjoint, compositions overlap.',
                         'Source reconstruction and weak activity are not lyric highlighting.',
                         'Continuation of own scratch weights, not a fresh initialization.',
                         'One early bounded fit; no convergence or general scaling conclusion.']}
    atomic_json(output, report)
    print(json.dumps({key: report[key] for key in ('updates', 'elapsed_seconds', 'gate_passed', 'decision')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    review(args.directory, args.output)
