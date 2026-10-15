"""Bounded one-time preparation of the lossless local pronunciation archive."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import time
from .core import atomic
from .lexicon_archive import digest


def linux(path):
    text = Path(path).resolve().as_posix()
    if len(text) < 3 or text[1:3] != ':/':
        raise ValueError('This builder targets the existing Windows/WSL checkout')
    return '/mnt/' + text[0].lower() + text[2:]


def prepare(source, index, output, deadline, builder=None, finalize=False):
    source, index, output = Path(source), Path(index), Path(output)
    if deadline <= time.time():
        raise TimeoutError('Work-period deadline')
    if (output / 'archive.json').exists():
        raise FileExistsError('Complete archive exists; preserved')
    info = json.loads((index / 'index.json').read_text())
    if source.stat().st_size != info['source_size'] or digest(source) != info['source_sha256']:
        raise ValueError('Pronunciation source differs from the indexed model')
    if digest(index / 'offsets.npy') != info['offsets_sha256']:
        raise ValueError('Pronunciation index checksum mismatch')
    if not finalize:
        if not builder or not Path(builder).is_file():
            raise ValueError('Compile and supply the local archive builder')
        if shutil.disk_usage(output.parent).free < 2 * 1024**3:
            raise ValueError('At least 2 GiB free is required for bounded preparation')
        remaining = min(600, deadline - time.time())
        if remaining <= 0:
            raise TimeoutError('Work-period deadline')
        with output.with_suffix('.build.log').open('x', encoding='utf-8') as log:
            subprocess.run(['wsl', '-d', 'Ubuntu-24.04', '--', 'timeout', '--signal=TERM',
                            '--kill-after=5s', str(remaining), linux(builder), linux(source),
                            linux(index / 'offsets.npy'), linux(output), str(info['states']), str(deadline)],
                           timeout=remaining + 10, check=True, stdout=log, stderr=subprocess.STDOUT)
    if time.time() >= deadline:
        raise TimeoutError('Work-period deadline; partial archive preserved')
    packed = json.loads((output / 'packed.json').read_text())
    if packed['source_states'] != info['states'] or (output / 'words.idx').stat().st_size != packed['words'] * 24:
        raise ValueError('Incomplete archive')
    receipt = {**packed, 'source_sha256': info['source_sha256'], 'index_sha256': info['offsets_sha256'],
               'created_at': datetime.now(timezone.utc).isoformat(),
               'mode': 'lossless per-word subgraphs; no acoustic model or pronunciation changes',
               'files': {name: {'bytes': (output / name).stat().st_size, 'sha256': digest(output / name)}
                         for name in ['core.bin', 'words.idx', 'lexicon.bin']}}
    if builder:
        receipt['builder_sha256'] = digest(builder)
    atomic(output / 'archive.json', receipt)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['source', 'index', 'output']:
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--builder', type=Path)
    parser.add_argument('--deadline', type=float, required=True)
    parser.add_argument('--finalize', action='store_true')
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.index, args.output, args.deadline, args.builder, args.finalize)))
