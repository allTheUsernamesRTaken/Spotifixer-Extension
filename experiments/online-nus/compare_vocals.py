"""Sequential matched raw/vocal packet replay; no reference annotations."""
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deadline', type=float, required=True)
    args = parser.parse_args()
    output = HERE / 'results/causal-vocals-v1'
    output.mkdir(parents=True, exist_ok=True)
    frozen = []
    for name in ('jam01', 'jam02', 'fresh03', 'fresh08', 'new01'):
        graph = HERE / 'results/transition-map-causal-v2/original' / name
        original = json.loads((graph / 'run.json').read_text())
        for kind in ('raw', 'vocals'):
            directory = output / kind / name
            if not (directory / 'run.json').exists():
                print(name, kind, flush=True)
                subprocess.run([sys.executable, str(HERE / 'run.py'),
                    '--audio', str(Path(original['lyrics']).with_name('audio.wav')), '--lyrics', original['lyrics'],
                    '--output', str(directory), '--reuse-graph', str(graph), '--binary', 'stream-v10',
                    '--frames', '60', '--stride', '1', '--score-memory', '5', '--beam', '100', '--max-active', '3000',
                    '--endpoint-scores', '--deadline', str(args.deadline),
                    *(['--causal-vocals'] if kind == 'vocals' else [])], check=True, cwd=ROOT)
            run = json.loads((directory / 'run.json').read_text())
            assert run['status'] == 'complete' and run['graph_sha256'] == original['graph_sha256']
            assert run['events_sha256'] == sha(directory / 'events.jsonl')
            assert bool(run.get('causal_vocals')) == (kind == 'vocals')
            frozen.append({'id': name, 'frontend': kind, 'output': str(directory.relative_to(ROOT)),
                'run_sha256': sha(directory / 'run.json'), 'prediction_sha256': sha(directory / 'events.jsonl')})
    target = output / 'frozen.json'
    if target.exists():
        assert json.loads(target.read_text()) == frozen
    else:
        target.write_text(json.dumps(frozen, indent=2) + '\n')
    print('All ten received vocal/raw predictions frozen before scoring', flush=True)


if __name__ == '__main__':
    main()
