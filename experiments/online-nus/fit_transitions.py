"""Execute and verify the frozen transition-MAP experiment without references."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def linux(path):
    value = path.resolve().as_posix()
    return '/mnt/' + value[0].lower() + value[2:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--deadline', type=float, required=True)
    parser.add_argument('--speech-only', action='store_true')
    args = parser.parse_args()
    if time.time() >= args.deadline:
        raise TimeoutError('Work deadline expired')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    vendor = ROOT / 'experiments/lyrics-alignment/.tools/vendor/NUSAutoLyrixAlign'
    model = vendor / 'exp_asru_PHON/chain/cnn-tdnn_sp/final.mdl'
    teacher = ROOT / 'experiments/cached-alignment/results/direct-eighteen-v1/ali.ark'
    binary = HERE / '.build/transition-map-v3'
    for name in ['transition_map.cc', 'fit_transitions.py', 'transition-map-plan-v1.json', 'transition-speech-plan-v3.json']:
        shutil.copyfile(HERE / name, output / name)
    meta = {'status': 'running', 'deadline_epoch': args.deadline,
            'plan_commit': '55446a2' if args.speech_only else '5983100',
            'speech_only': args.speech_only, 'model_sha256': sha(model), 'teacher_sha256': sha(teacher),
            'binary_sha256': sha(binary), 'reference_role': 'none read; teacher transition IDs only',
            'train': [f'eval{i:02}' for i in range(1, 7)], 'silver_validation': ['eval07', 'eval08'],
            'source_sha256': {name: sha(output / name) for name in ['transition_map.cc', 'fit_transitions.py']}}
    (output / 'run.json').write_text(json.dumps(meta, indent=2))
    command = ['wsl', '-d', 'Ubuntu-24.04', '--', 'timeout', str(min(180, int(args.deadline-time.time()))),
               'singularity', 'exec', '--bind', '/mnt/c:/mnt/c', linux(vendor / 'kaldi.simg'),
               linux(binary), '--adapt-silence=' + str(not args.speech_only).lower(),
               linux(model), 'ark:' + linux(teacher), linux(output)]
    tick = time.perf_counter()
    with (output / 'fit.log').open('w') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    meta['training_wall_seconds'] = time.perf_counter() - tick
    # Independently verify every posterior update against the closed-form MAP
    # equation, rather than accept a successful Kaldi process as correctness.
    rows = list(csv.DictReader((output / 'transition-stats.tsv').open(), delimiter='\t'))
    totals = {}
    for row in rows:
        totals[row['state']] = totals.get(row['state'], 0) + float(row['count'])
    errors = [abs(float(row['after']) - (float(row['count']) + 5*float(row['before'])) /
                  (totals[row['state']] + 5)) for row in rows]
    if max(errors) > 1e-6:
        raise ValueError('Independent MAP formula verification failed')
    if args.speech_only and any(float(row['count']) or abs(float(row['before'])-float(row['after'])) > 1e-7
                               for row in rows if int(row['phone']) <= 25):
        raise ValueError('Silence transitions changed in the speech-only ablation')
    meta.update(status='complete', max_map_formula_error=max(errors),
                adapted_model_sha256=sha(output / 'final.mdl'),
                training=json.loads((output / 'training.json').read_text()))
    (output / 'run.json').write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta['training']), flush=True)


if __name__ == '__main__':
    main()
