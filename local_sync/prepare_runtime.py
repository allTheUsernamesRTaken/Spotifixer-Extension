"""Prepare a local Kaldi CPU runtime without copying the Singularity image.

Uses only already installed assets. This is a private local build, not an asset
download or public distribution tool. Existing output directories are preserved.
"""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import subprocess
import time
from .core import ROOT,atomic
from .lexicon_archive import digest

VENDOR = ROOT/'experiments/lyrics-alignment/.tools/vendor/NUSAutoLyrixAlign'
TOOLS = ['compute-mfcc-feats','copy-feats','compile-train-graphs','nnet3-align-compiled',
         'linear-to-nbest','lattice-align-words','nbest-to-ctm']


def linux(path):
    value = Path(path).resolve().as_posix()
    if value[1:3] != ':/': raise ValueError('Expected local Windows drive')
    return '/mnt/'+value[0].lower()+value[2:]


def prepare(output,deadline,resume=False):
    output = output.resolve()
    relative = output.relative_to((ROOT/'local_sync/.state').resolve())
    if not relative.parts: raise ValueError('Runtime must have its own state subdirectory')
    if output.exists() and not resume: raise FileExistsError('Runtime output exists; preserved. Use --resume to retain prior manifests and add dependencies.')
    if deadline-time.time()<60: raise TimeoutError('Insufficient work-period time')
    if shutil.disk_usage(output.parent).free < 2*1024**3: raise ValueError('Need at least 2 GiB free')
    output.mkdir(parents=True,exist_ok=resume)
    began = time.perf_counter()
    if resume:
        if (output/'runtime.json').exists():
            previous = validate(output)
            if previous['source_image_sha256'] != digest(VENDOR/'kaldi.simg'):
                raise ValueError('Source image changed; preserve this runtime and build a new one')
        history = output/'history'; history.mkdir(exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
        for name in ['runtime.json','build.json','extract_runtime.sh','extraction.log']:
            if (output/name).is_file(): shutil.copyfile(output/name,history/(stamp+'-'+name))
    source = Path(__file__).with_name('extract_runtime.sh')
    shutil.copyfile(source,output/'extract_runtime.sh')
    atomic(output/'build.json',{'status':'building','started_at':datetime.now(timezone.utc).isoformat(),
        'deadline_epoch':deadline,'extractor_sha256':digest(source),'source_image':str(VENDOR/'kaldi.simg')})
    command = ['wsl','-d','Ubuntu-24.04','--','timeout',str(min(180,int(deadline-time.time()))),
        'singularity','exec','--bind','/mnt/c:/mnt/c',linux(VENDOR/'kaldi.simg'),
        'bash',linux(source),linux(VENDOR),linux(output)]
    with (output/'extraction.log').open('w') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    (output/'path.sh').write_text('''#!/usr/bin/env bash
runtime_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PATH="$runtime_root/bin:$PATH"
export LD_LIBRARY_PATH="$runtime_root/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LC_ALL=C
unset runtime_root
''',newline='\n')
    files = {p.relative_to(output).as_posix():{'bytes':p.stat().st_size,'sha256':digest(p)}
        for p in sorted(output.rglob('*')) if p.is_file() and p.name not in ['build.json','extraction.log','runtime.json']}
    total = sum(f['bytes'] for f in files.values())
    if total > 1536*1024**2: raise ValueError('Runtime exceeded the 1.5 GiB output bound')
    info = {'schema':1,'mode':'local extracted Kaldi CPU runtime; host Ubuntu-24.04 system libraries',
        'created_at':datetime.now(timezone.utc).isoformat(),'total_bytes':total,
        'source_image_sha256':digest(VENDOR/'kaldi.simg'),'files':files,
        'build_seconds':time.perf_counter()-began,'tools':TOOLS}
    atomic(output/'runtime.json',info)
    print(json.dumps({k:info[k] for k in ['total_bytes','build_seconds','mode']}),flush=True)


def validate(directory):
    directory = Path(directory).resolve()
    info = json.loads((directory/'runtime.json').read_text())
    if info.get('schema') != 1 or info.get('tools') != TOOLS:
        raise ValueError('Unsupported local CPU runtime')
    for name in ['path.sh',*[f'bin/{tool}' for tool in TOOLS],
                 'exp_asru_PHON/chain/cnn-tdnn_sp/final.mdl','exp_asru_PHON/chain/cnn-tdnn_sp/tree',
                 'data/lang_asru_PHON_final_mirex/words.txt','data/lang_asru_PHON_final_mirex/oov.int',
                 'data/lang_asru_PHON_final_mirex/phones/disambig.int',
                 'data/lang_asru_PHON_final_mirex/phones/word_boundary.int',
                 'utils/int2sym.pl','conf/mfcc_hires.conf']:
        if name not in info['files']: raise ValueError('Incomplete local CPU runtime')
    for name,expected in info['files'].items():
        path = directory/name
        path.resolve().relative_to(directory)
        if path.stat().st_size != expected['bytes'] or digest(path) != expected['sha256']:
            raise ValueError('Local CPU runtime file changed: '+name)
    return info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--deadline',type=float,required=True)
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    prepare(args.output,args.deadline,args.resume)
