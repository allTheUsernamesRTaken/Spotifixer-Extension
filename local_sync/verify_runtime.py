"""Run a real alignment from isolated helper source with only standard Python.

Audio/plain-lyrics paths are made explicit. No reference annotation is accepted.
The isolated root contains no research code, original vendor tree, or image.
"""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from .core import ROOT,atomic
from .lexicon_archive import digest


def verify(config,output,runtime,archive,ffmpeg,deadline,expected_ctm=None):
    if deadline-time.time()<45: raise TimeoutError('Insufficient work-period time')
    output=output.resolve();output.mkdir(parents=True,exist_ok=False)
    isolated=output/'isolated-root';package=isolated/'local_sync';package.mkdir(parents=True)
    names=['__init__.py','core.py','server.py','fast_nus.py','fast_nus.sh','launch_fast_nus.sh',
           'convert.py','lexicon_archive.py','fst_index.py','prepare_runtime.py','resources.py','acoustic_support.py']
    for name in names: shutil.copyfile(Path(__file__).with_name(name),package/name)
    original=json.loads(config.read_text())
    if any('reference' in job for job in original['jobs']): raise ValueError('Inference config must not contain annotations')
    prepared={'mode':'isolated standard-library CPU runtime test; audio and plain lyrics only','jobs':[]}
    for job in original['jobs']:
        prepared['jobs'].append({'id':job['id'],'audio':str((ROOT/job['audio']).resolve()),
                                'lyrics':str((ROOT/job['lyrics']).resolve())})
    atomic(output/'input.json',prepared)
    result=output/'alignment'
    command=[sys.executable,'-S','-m','local_sync.fast_nus','--config',str(output/'input.json'),
        '--output',str(result),'--runtime',str(runtime.resolve()),'--archive',str(archive.resolve()),
        '--ffmpeg',str(ffmpeg.resolve()),'--acoustic-scores','--deadline',str(deadline)]
    began=time.perf_counter()
    with (output/'worker.log').open('w') as log:
        subprocess.run(command,cwd=isolated,stdout=log,stderr=subprocess.STDOUT,check=True,
                       timeout=min(180,int(deadline-time.time())))
    run=json.loads((result/'run.json').read_text())
    if run['status']!='complete' or run.get('runtime_backend')!='direct':
        raise ValueError('Isolated learner did not use the direct runtime')
    expected=digest(expected_ctm) if expected_ctm else None
    actual=digest(result/'ctm')
    if expected is not None and actual != expected:
        raise ValueError('Isolated recording timestamps changed; preserve outputs for inspection')
    receipt={'mode':'actual model alignment from isolated helper source; no research modules/vendor tree; no Singularity invocation',
        'passed':True,'created_at':datetime.now(timezone.utc).isoformat(),'site_packages_disabled':True,
        'source_sha256':{name:digest(package/name) for name in names},'config_sha256':digest(config),
        'runtime_manifest_sha256':digest(runtime/'runtime.json'),'ctm_sha256':actual,
        'ctm_matches_expected':actual==expected if expected else None,
        'elapsed_seconds':time.perf_counter()-began,'pipeline_seconds':run['pipeline_seconds'],
        'preparation_peak_working_set_bytes':run.get('preparation_process_peak_working_set_bytes'),
        'largest_linux_child_rss_kib':run.get('peak_child_rss_kib')}
    atomic(output/'verification.json',receipt)
    print(json.dumps({k:receipt[k] for k in ['passed','site_packages_disabled','ctm_matches_expected','elapsed_seconds']}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['config','output','runtime','archive','ffmpeg']: parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--deadline',type=float,required=True)
    parser.add_argument('--expected-ctm',type=Path)
    args=parser.parse_args()
    verify(args.config,args.output,args.runtime,args.archive,args.ffmpeg,args.deadline,args.expected_ctm)
