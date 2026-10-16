"""Fixed paired causal runs. This command never reads reference annotations."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deadline', type=float, required=True)
    parser.add_argument('--speech-only', action='store_true')
    args = parser.parse_args()
    output = HERE / ('results/transition-map-causal-v3' if args.speech_only else 'results/transition-map-causal-v2')
    output.mkdir(parents=True, exist_ok=True)
    source = HERE / ('results/transition-map-v3' if args.speech_only else 'results/transition-map-v2')
    training = json.loads((source / 'run.json').read_text())
    assert training['status'] == 'complete' and training['training']['serialized_acoustic_model_equal']
    models = {'original': ROOT / 'experiments/lyrics-alignment/.tools/vendor/NUSAutoLyrixAlign/exp_asru_PHON/chain/cnn-tdnn_sp/final.mdl',
              'adapted': source / 'final.mdl'}
    config = json.loads((ROOT / 'experiments/cached-alignment/results/direct-eighteen-v1/config.json').read_text())
    jobs = {job['id']: job for job in config['jobs']}
    for name in ('jam01', 'jam02'):
        directory = ROOT / f'experiments/lyrics-alignment/input/jamendo/{name}'
        jobs[name] = {'audio': str(directory / 'audio.wav'), 'lyrics': str(directory / 'lyrics.txt')}
    frozen = []
    for name in ('jam01', 'jam02', 'fresh03', 'fresh08', 'new01'):
        for kind, model in models.items():
            directory = output / kind / name
            if args.speech_only and kind == 'original':
                directory = HERE / 'results/transition-map-causal-v2/original' / name
            if time.time() >= args.deadline:
                raise TimeoutError('Work deadline expired')
            if not (directory / 'run.json').exists():
                command = [sys.executable, str(HERE / 'run.py'), '--audio', str(ROOT / jobs[name]['audio']),
                           '--lyrics', str(ROOT / jobs[name]['lyrics']), '--output', str(directory),
                           '--model', str(model), '--lexicon-archive', str(ROOT / 'local_sync/.state/lexicon-archive-v1'),
                           '--binary', 'stream-v10', '--frames', '60', '--stride', '.24', '--beam', '100',
                           '--max-active', '3000', '--endpoint-scores', '--forward-mass', '--original-forward-weights',
                           '--deadline', str(args.deadline)]
                print(name, kind, flush=True)
                subprocess.run(command, check=True, cwd=ROOT)
            run = json.loads((directory / 'run.json').read_text())
            assert run['status'] == 'complete' and run['model_override_sha256'] == sha(model)
            assert run['frames_per_chunk'] == 60 and run['stride'] == .24 and run['beam'] == 100
            assert run['max_active'] == 3000 and run['forward_mass'] and run['original_forward_weights']
            assert run['source_sha256']['compile_graph.sh'] == sha(HERE / 'compile_graph.sh')
            assert run['events_sha256'] == sha(directory / 'events.jsonl')
            frozen.append({'id': name, 'model': kind, 'output': str(directory.relative_to(ROOT)),
                           'graph_sha256': run['graph_sha256'],
                           'run_sha256': sha(directory / 'run.json'),
                           'prediction_sha256': sha(directory / 'events.jsonl')})
    for name in ('jam01', 'jam02', 'fresh03', 'fresh08', 'new01'):
        assert len({row['graph_sha256'] for row in frozen if row['id'] == name}) == 2, 'Transition priors did not reach graph'
    target = output / 'frozen.json'
    if target.exists():
        assert json.loads(target.read_text()) == frozen
    else:
        target.write_text(json.dumps(frozen, indent=2) + '\n')
    print('All ten predictions frozen before any annotation evaluation', flush=True)


if __name__ == '__main__':
    main()
