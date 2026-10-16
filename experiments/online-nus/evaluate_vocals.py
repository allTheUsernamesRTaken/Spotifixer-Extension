"""Availability-aware scoring only after all raw/vocal predictions are frozen."""
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/streaming-alignment'))
from evaluate import evaluate_directory, distribution


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    output = ROOT / 'experiments/online-nus/results/causal-vocals-v1'
    rows = json.loads((output / 'frozen.json').read_text())
    assert {(row['id'], row['frontend']) for row in rows} == {
        (name, kind) for name in ('jam01', 'jam02', 'fresh03', 'fresh08', 'new01') for kind in ('raw', 'vocals')}
    for row in rows:
        directory = ROOT / row['output']
        assert sha(directory / 'run.json') == row['run_sha256']
        assert sha(directory / 'events.jsonl') == row['prediction_sha256']
    for row in rows:
        directory = ROOT / row['output']
        run = json.loads((directory / 'run.json').read_text())
        report = evaluate_directory(directory, Path(run['lyrics']).with_name('reference.json'))
        row['metrics'] = {key: report[key] for key in ('correct_line_coverage', 'accuracy_when_predicting',
            'unacquired_lines', 'sung_abstention_rate', 'nonsung_prediction_rate', 'end_to_end_seconds',
            'queue_seconds', 'real_time_factor')}
        events = [json.loads(line) for line in (directory / 'events.jsonl').read_text().splitlines()]
        row['vocal_seconds'] = distribution([e['vocal_seconds'] for e in events])
        row['decoder_seconds'] = distribution([e['decoder_seconds'] for e in events])
        row['frontend_readiness'] = run.get('causal_vocals')
        row['decoder_readiness_seconds'] = run['startup_roundtrip_seconds']
        row['peak_gpu_allocated_bytes'] = run.get('peak_gpu_allocated_bytes')
        row['source_sha256'] = run['source_sha256']
        row['evaluation_sha256'] = sha(directory / 'evaluation.json')
        row['passes_gate'] = report['correct_line_coverage'] >= .85 and (report['accuracy_when_predicting'] or 0) >= .95 and report['end_to_end_seconds']['p95'] < 2
        print(row['id'], row['frontend'], json.dumps(row['metrics']), flush=True)
    accepted = all(row['passes_gate'] for row in rows if row['frontend'] == 'vocals')
    result = {'plan_commit': '4ff8d79', 'implementation_commit': '72fcaf8',
              'mode': 'received-window vocal separation plus original NUS causal replay; no playback delay',
              'reference_role': 'evaluation only after all ten predictions completed and hashed',
              'limits': 'Inspected regression data, not live-browser or fresh heldout. Demucs architecture is noncausal; its wrapper receives past PCM only.',
              'decision': 'passes frozen regression gates' if accepted else 'rejected for serving; frozen causal quality gate failed',
              'songs': rows}
    (ROOT / 'docs/evidence/2026-10-16/causal-vocals-v1.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
