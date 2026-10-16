"""Fixed causal replay for the teacher-trained head. No references accepted."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--deadline', type=float, required=True)
    args = p.parse_args()
    learned = HERE/'results/phone-head-v1'
    export = json.loads((learned/'export.json').read_text())
    training = json.loads((learned/'training.json').read_text())
    model = learned/'final.mdl'
    assert export['passed'] and export['model_sha256'] == sha(model)
    assert all(training['final_validation'][name]['ce'] < training['initial_validation'][name]['ce']
               for name in training['silver_validation'])
    output = HERE/'results/phone-head-causal-v1'
    output.mkdir(parents=True, exist_ok=True)
    frozen = []
    for name in ('jam01', 'jam02', 'fresh03', 'fresh08', 'new01'):
        control = HERE/'results/transition-map-causal-v2/original'/name
        previous = json.loads((control/'run.json').read_text())
        directory = output/name
        if not (directory/'run.json').exists():
            print(name, flush=True)
            subprocess.run([sys.executable, str(HERE/'run.py'), '--audio', str(Path(previous['lyrics']).with_name('audio.wav')),
                '--lyrics', previous['lyrics'], '--output', str(directory), '--model', str(model),
                '--lexicon-archive', str(ROOT/'local_sync/.state/lexicon-archive-v1'), '--binary', 'stream-v10',
                '--frames', '60', '--stride', '.24', '--beam', '100', '--max-active', '3000', '--endpoint-scores',
                '--forward-mass', '--original-forward-weights', '--deadline', str(args.deadline)], check=True, cwd=ROOT)
        run = json.loads((directory/'run.json').read_text())
        assert run['status'] == 'complete' and run['model_override_sha256'] == sha(model)
        assert run['graph_sha256'] == previous['graph_sha256'], 'Phoneme head changed original transition graph'
        assert run['events_sha256'] == sha(directory/'events.jsonl')
        frozen.append({'id': name, 'output': str(directory.relative_to(ROOT)), 'control': str(control.relative_to(ROOT)),
                       'run_sha256': sha(directory/'run.json'), 'prediction_sha256': sha(directory/'events.jsonl')})
    target = output/'frozen.json'
    if target.exists():
        assert json.loads(target.read_text()) == frozen
    else:
        target.write_text(json.dumps(frozen, indent=2)+'\n')
    print('All five trained-head predictions frozen before scoring', flush=True)


if __name__ == '__main__':
    main()
