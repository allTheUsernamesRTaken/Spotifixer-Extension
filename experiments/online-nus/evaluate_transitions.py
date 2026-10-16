"""Score frozen paired predictions; this is the only stage reading references."""
import hashlib
import json
from pathlib import Path
import sys
import argparse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/streaming-alignment'))
from evaluate import evaluate_directory


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--speech-only', action='store_true')
    args = parser.parse_args()
    version = 'v3' if args.speech_only else 'v2'
    directory = ROOT / f'experiments/online-nus/results/transition-map-causal-{version}'
    frozen = json.loads((directory / 'frozen.json').read_text())
    assert {(row['id'], row['model']) for row in frozen} == {
        (name, model) for name in ('jam01', 'jam02', 'fresh03', 'fresh08', 'new01')
        for model in ('original', 'adapted')}
    for row in frozen:
        output = ROOT / row['output']
        assert sha(output / 'events.jsonl') == row['prediction_sha256']
        assert sha(output / 'run.json') == row['run_sha256']
    # All ten prediction files verified before any reference is opened.
    for row in frozen:
        output = ROOT / row['output']
        run = json.loads((output / 'run.json').read_text())
        if args.speech_only and row['model'] == 'original':
            report = json.loads((output / 'evaluation.json').read_text())
        else:
            report = evaluate_directory(output, Path(run['lyrics']).with_name('reference.json'))
        row['metrics'] = {key: report[key] for key in ('correct_line_coverage', 'accuracy_when_predicting',
            'unacquired_lines', 'sung_abstention_rate', 'end_to_end_seconds', 'real_time_factor')}
        row['passes_gate'] = (report['correct_line_coverage'] >= .85
            and (report['accuracy_when_predicting'] or 0) >= .95 and report['end_to_end_seconds']['p95'] < 2)
        row['evaluation_sha256'] = sha(output / 'evaluation.json')
        print(row['id'], row['model'], json.dumps(row['metrics']), flush=True)
    training = json.loads((ROOT / f'experiments/online-nus/results/transition-map-{version}/run.json').read_text())
    silver_pass = all(row['adapted_loglike_per_frame'] >= row['original_loglike_per_frame']
                      for row in training['training']['validation'])
    accepted = silver_pass and all(row['passes_gate'] for row in frozen if row['model'] == 'adapted')
    receipt = {'plan_commit': '55446a2' if args.speech_only else '5983100',
        'speech_only': args.speech_only,
        'mode': 'causal received-PCM replay; paired original and teacher-MAP transition models',
        'reference_role': 'evaluation only after all ten predictions completed and hashed',
        'training': training, 'silver_validation_pass': silver_pass,
        'decision': 'passes frozen regression gates' if accepted else 'rejected for serving; frozen causal quality gate failed',
        'limits': 'Inspected regression data, not fresh heldout generalization. Teacher transition likelihood is not alignment accuracy.',
        'songs': frozen}
    (ROOT / f'docs/evidence/2026-10-16/transition-map-{version}.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()
