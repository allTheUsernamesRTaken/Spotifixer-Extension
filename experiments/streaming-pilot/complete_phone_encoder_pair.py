"""Finish the two already authorized local2000update arms serially.

Small bounded batch, not a scheduler: wait on the exact owned scratch process,
require its completed matching contract, then run/resume the pretrained arm.
No quality selection/promotion, downloads, uploads or cloud actions occur.
"""
import argparse
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import subprocess
from time import time
from data import HERE,ROOT,atomic_json,sha256
from recovery import process_lock,utc_now


def wait_owned(pid,deadline,max_wait):
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=(wintypes.DWORD,wintypes.BOOL,wintypes.DWORD);kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes=(wintypes.HANDLE,wintypes.DWORD);kernel.WaitForSingleObject.restype=wintypes.DWORD
    kernel.CloseHandle.argtypes=(wintypes.HANDLE,)
    handle=kernel.OpenProcess(0x00100000,False,pid)  # SYNCHRONIZE only, no terminate right.
    if not handle:raise ProcessLookupError('Owned trainer no longer available; inspect its saved state')
    end=min(deadline,time()+max_wait)
    try:
        while time()<end:
            value=kernel.WaitForSingleObject(handle,5000)
            if value==0:return
            if value!=258:raise OSError('Unable to observe owned process')
        raise TimeoutError('Owned-trainer wait budget/deadline reached')
    finally:kernel.CloseHandle(handle)


def main(args):
    args.output.mkdir(parents=True,exist_ok=True)
    with process_lock(args.output/'batch.lock'):
        source=HERE/'results/emformer-phone-scratch-v1';target=HERE/'results/emformer-phone-pretrained-v1'
        read=lambda path:json.loads(path.read_text())
        first,second=read(source/'run.json'),read(target/'run.json')
        a,b=first['contract'],second['contract']
        differences={key for key in a if a[key]!=b[key]}
        if (differences!={'initialization','initialization_scope'} or a['steps']!=2000
                or a['initialization']!='scratch' or b['initialization']!='pretrained'):
            raise ValueError('Not the frozen same-data initialization pair')
        for name,digest in a['sources'].items():
            if sha256(HERE/name)!=digest:raise ValueError('Live comparable source changed: '+name)
        plan={'schema':1,'status':'waiting_owned_scratch','pid':os.getpid(),'started_at':utc_now(),
            'source_pid':args.wait_pid,'deadline':args.deadline,'batch_source_sha256':sha256(Path(__file__)),
            'scope':'finish existing local matched2000update pair only, one heavy GPU child at a time; no quality promotion',
            'source':str(source.resolve()),'target':str(target.resolve())}
        path=args.output/'batch.json'
        if path.exists():
            old=read(path)
            if old['batch_source_sha256']!=plan['batch_source_sha256']:raise ValueError('Preserve old batch source')
            if old['status']=='complete':return
        atomic_json(path,plan)
        try:
            if time()>=args.deadline:raise TimeoutError('Work-period deadline')
            if first['status']=='running':
                if first.get('pid')!=args.wait_pid:raise ValueError('Scratch owner changed; inspect before launching')
                wait_owned(args.wait_pid,args.deadline,args.max_wait_seconds)
            first=read(source/'run.json')
            if first['status']!='complete' or first.get('step')!=2000:raise ValueError('Scratch stopped before matched2000budget; do not launch unmatched arm')
            second=read(target/'run.json')
            if second['status']=='running':wait_owned(second['pid'],args.deadline,args.max_wait_seconds)
            second=read(target/'run.json')
            if second['status']=='complete' and second.get('step')==2000:
                plan.update(status='complete',reason='both arms already complete');atomic_json(path,plan);return
            if second['status']!='checkpointed_budget_stop':raise ValueError('Target has an unexpected state')
            if (target/'stop-request.json').exists():raise ValueError('Respect target stop request')
            if time()>=args.deadline:raise TimeoutError('Work-period deadline')
            command=[str(ROOT/'experiments/lyrics-alignment/.venv/Scripts/python.exe'),'-X','utf8',str(HERE/'train_emformer_phone.py'),
                '--initialization','pretrained','--corpus',str(HERE/'results/nus48e-corpus-v1'),
                '--audit',str(HERE/'results/nus48e-corpus-audit-v1/audit.json'),
                '--backgrounds',str(HERE/'results/musdb-instrumental-train-v2'),'--output',str(target),
                '--steps','2000','--eval-every','100','--stop-after','2000','--max-seconds','2400','--deadline',str(args.deadline)]
            with (args.output/'pretrained-training.log').open('ab',buffering=0) as log:
                child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                plan.update(status='training_pretrained',launcher_pid=child.pid,command=command);atomic_json(path,plan)
                code=child.wait()
            final=read(target/'run.json')
            plan.update(status='complete' if code==0 and final['status']=='complete' and final.get('step')==2000 else 'stopped_target_incomplete',
                exit_code=code,target_status=final['status'],target_step=final.get('step'),finished_at=utc_now())
            atomic_json(path,plan);print(json.dumps(plan),flush=True)
        except Exception as error:
            plan.update(status='stopped_for_review',error=str(error),finished_at=utc_now());atomic_json(path,plan)
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--wait-pid',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--deadline',type=float,required=True)
    parser.add_argument('--max-wait-seconds',type=int,default=3000);args=parser.parse_args()
    if args.wait_pid<=0 or not 1<=args.max_wait_seconds<=3600:parser.error('Invalid owned-process wait')
    main(args)
