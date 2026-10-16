"""Fixed pretrained-head causal comparison, without reading annotations."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def linux(path):
    value = path.resolve().as_posix()
    return '/mnt/' + value[0].lower() + value[2:]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--deadline', type=float, required=True)
    args = p.parse_args()
    if time.time() >= args.deadline:
        raise TimeoutError('Work deadline expired')
    output = HERE / 'results/xent-head-v1'
    output.mkdir(parents=True, exist_ok=True)
    model = output / 'final.mdl'
    vendor = ROOT / 'experiments/lyrics-alignment/.tools/vendor/NUSAutoLyrixAlign'
    original = vendor / 'exp_asru_PHON/chain/cnn-tdnn_sp/final.mdl'
    if not (output / 'model.json').exists():
        with (output / 'extract.log').open('w') as log:
            result = subprocess.run(['wsl', '-d', 'Ubuntu-24.04', '--', 'timeout', '90', 'singularity', 'exec',
                '--bind', '/mnt/c:/mnt/c', linux(vendor / 'kaldi.simg'), linux(HERE / '.build/extract-xent-v1'),
                linux(original), linux(model)], stderr=log, stdout=subprocess.PIPE, check=True)
        meta = json.loads(result.stdout)
        assert meta['pdfs'] == 5448 and meta['unchanged_transition_model'] and meta['exact_pretrained_parameters']
        meta.update(source_sha256=sha(HERE / 'extract_xent.cc'), original_sha256=sha(original),
                    selected_sha256=sha(model), plan_commit='517e2d8')
        (output / 'model.json').write_text(json.dumps(meta, indent=2))
        shutil.copyfile(HERE / 'extract_xent.cc', output / 'extract-source.cc')
    else:
        assert json.loads((output / 'model.json').read_text())['selected_sha256'] == sha(model)
    frozen = []
    for name in ('jam01', 'jam02', 'fresh03', 'fresh08', 'new01'):
        control = HERE / 'results/transition-map-causal-v2/original' / name
        previous = json.loads((control / 'run.json').read_text())
        assert previous['status'] == 'complete' and previous['model_override_sha256'] == sha(original)
        assert previous['source_sha256']['compile_graph.sh'] == sha(HERE / 'compile_graph.sh')
        directory = output / name
        if not (directory / 'run.json').exists():
            print(name, flush=True)
            subprocess.run([sys.executable, str(HERE / 'run.py'), '--audio', str(Path(previous['lyrics']).with_name('audio.wav')),
                '--lyrics', previous['lyrics'], '--output', str(directory), '--model', str(model),
                '--lexicon-archive', str(ROOT / 'local_sync/.state/lexicon-archive-v1'), '--binary', 'stream-v10',
                '--frames', '60', '--stride', '.24', '--beam', '100', '--max-active', '3000', '--endpoint-scores',
                '--forward-mass', '--original-forward-weights', '--deadline', str(args.deadline)], cwd=ROOT, check=True)
        run = json.loads((directory / 'run.json').read_text())
        assert run['status'] == 'complete' and run['model_override_sha256'] == sha(model)
        assert previous['graph_sha256'] == run['graph_sha256'], 'Selecting acoustic head changed lyric graph'
        assert run['events_sha256'] == sha(directory / 'events.jsonl')
        frozen.append({'id': name, 'output': str(directory.relative_to(ROOT)), 'control': str(control.relative_to(ROOT)),
                       'prediction_sha256': sha(directory / 'events.jsonl'), 'run_sha256': sha(directory / 'run.json')})
    target = output / 'frozen.json'
    if target.exists():
        assert json.loads(target.read_text()) == frozen
    else:
        target.write_text(json.dumps(frozen, indent=2) + '\n')
    print('All five auxiliary-head predictions frozen before scoring', flush=True)


if __name__ == '__main__':
    main()
