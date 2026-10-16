"""Score frozen paired predictions; this is the only stage reading references."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/streaming-alignment'))
from evaluate import evaluate_directory


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    directory = ROOT / 'experiments/online-nus/results/transition-map-causal-v1'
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
        report = evaluate_directory(output, Path(run['lyrics']).with_name('reference.json'))
        row['metrics'] = {key: report[key] for key in ('correct_line_coverage', 'accuracy_when_predicting',
            'unacquired_lines', 'sung_abstention_rate', 'end_to_end_seconds', 'real_time_factor')}
        row['passes_gate'] = (report['correct_line_coverage'] >= .85
            and (report['accuracy_when_predicting'] or 0) >= .95 and report['end_to_end_seconds']['p95'] < 2)
        row['evaluation_sha256'] = sha(output / 'evaluation.json')
        print(row['id'], row['model'], json.dumps(row['metrics']), flush=True)
    training = json.loads((ROOT / 'experiments/online-nus/results/transition-map-v2/run.json').read_text())
    silver_pass = all(row['adapted_loglike_per_frame'] >= row['original_loglike_per_frame']
                      for row in training['training']['validation'])
    accepted = silver_pass and all(row['passes_gate'] for row in frozen if row['model'] == 'adapted')
    receipt = {'plan_commit': '5983100', 'implementation_commit': 'ec7cca0',
        'mode': 'causal received-PCM replay; paired original and teacher-MAP transition models',
        'reference_role': 'evaluation only after all ten predictions completed and hashed',
        'training': training, 'silver_validation_pass': silver_pass,
        'decision': 'passes frozen regression gates' if accepted else 'rejected for serving; frozen causal quality gate failed',
        'limits': 'Inspected regression data, not fresh heldout generalization. Teacher transition likelihood is not alignment accuracy.',
        'songs': frozen}
    (ROOT / 'docs/evidence/2026-10-16/transition-map-v1.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()
