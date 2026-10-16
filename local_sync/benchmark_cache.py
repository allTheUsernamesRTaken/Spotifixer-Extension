"""Bounded local cache-only cost measurement; never prints or exports the key."""
import argparse
from datetime import datetime,timezone
import http.client
import json
import math
import os
from pathlib import Path
import queue
import re
import statistics
import subprocess
import sys
import threading
import time
from .core import ROOT
from .lexicon_archive import digest


def process_usage(pid):
    if os.name != 'nt': return {'peak_working_set_bytes':None,'cpu_seconds':None}
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_=[('cb',wintypes.DWORD),('faults',wintypes.DWORD)]+[(name,ctypes.c_size_t) for name in
            ['peak_ws','ws','peak_paged','paged','peak_nonpaged','nonpaged','pagefile','peak_pagefile']]
    kernel=ctypes.windll.kernel32
    kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.CloseHandle.argtypes=[wintypes.HANDLE]
    kernel.GetProcessTimes.argtypes=[wintypes.HANDLE,*([ctypes.POINTER(wintypes.FILETIME)]*4)]
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
    handle=kernel.OpenProcess(0x0400|0x0010,False,pid)
    if not handle: raise OSError('Cannot measure owned helper process')
    try:
        memory=Counters();memory.cb=ctypes.sizeof(memory)
        if not ctypes.windll.psapi.GetProcessMemoryInfo(handle,ctypes.byref(memory),memory.cb):
            raise OSError('Cannot read helper memory counters')
        stamps=[wintypes.FILETIME() for _ in range(4)]
        if not kernel.GetProcessTimes(handle,*(ctypes.byref(s) for s in stamps)):
            raise OSError('Cannot read helper CPU counters')
        seconds=lambda s:((s.dwHighDateTime<<32)+s.dwLowDateTime)*1e-7
        return {'peak_working_set_bytes':memory.peak_ws,'cpu_seconds':sum(seconds(s) for s in stamps[2:])}
    finally: kernel.CloseHandle(handle)


def run(state,cache_path,output,count,duration=None):
    if not 1 <= count <= 100: raise ValueError('Use 1 to 100 bounded requests')
    if output.exists(): raise FileExistsError('Benchmark receipt exists; preserved')
    if cache_path.stat().st_size > 2*1024**2: raise ValueError('Cache exceeds bound')
    entry=json.loads(cache_path.read_text())
    track=dict(entry['track'])
    if duration is not None: track['duration']=duration
    lines=[s['text'] for s in entry['segments']]
    token=(state/'helper-key.txt').read_text().strip()
    if len(token)<32: raise ValueError('Configured helper key is required')
    original=digest(cache_path)
    jobs=lambda:sorted(p.name for p in (state/'jobs').glob('*'))
    before_jobs=jobs()
    started=time.perf_counter()
    # On Windows a venv python.exe is a redirector that spawns the actual Python
    # process. Use the base interpreter directly and verify the HTTP server PID;
    # otherwise memory/CPU counters describe the idle launcher, not the helper.
    interpreter=getattr(sys,'_base_executable',None) or sys.executable
    helper=subprocess.Popen([interpreter,'-S','-m','local_sync.server','--cache-only','--state',str(state.resolve()),'--port','0'],
        cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    ready=queue.Queue()
    threading.Thread(target=lambda:ready.put(helper.stdout.readline()),daemon=True).start()
    try:
        line=ready.get(timeout=10)
        match=re.search(r'http://127\.0\.0\.1:(\d+)',line)
        if not match: raise RuntimeError('Cache-only helper did not become ready')
        port=int(match[1])
        connection=http.client.HTTPConnection('127.0.0.1',port,timeout=3)
        connection.request('GET','/health')
        health=json.loads(connection.getresponse().read());connection.close()
        if health['learning_enabled']: raise RuntimeError('Unexpected recording-enabled helper')
        if health.get('process_id')!=helper.pid:
            raise RuntimeError('Helper serving PID differs from owned subprocess; resource measurement refused')
        startup=time.perf_counter()-started
        usage_before=process_usage(helper.pid)
        timings=[]
        for _ in range(count):
            connection=http.client.HTTPConnection('127.0.0.1',port,timeout=3)
            tick=time.perf_counter()
            connection.request('POST','/cache',json.dumps({'track':track,'lines':lines}),
                {'Content-Type':'application/json','X-Spotifixer-Key':token})
            response=connection.getresponse();value=json.loads(response.read());connection.close()
            timings.append(time.perf_counter()-tick)
            if response.status!=200 or value['status']!='cached' or len(value['timings'])!=len(lines):
                raise RuntimeError('Saved cache lookup did not match')
        usage_after=process_usage(helper.pid)
        connection=http.client.HTTPConnection('127.0.0.1',port,timeout=3)
        connection.request('POST','/sessions',json.dumps({'track':{**track,'key':track['key']+'-benchmark-miss'},'lines':lines}),
            {'Content-Type':'application/json','X-Spotifixer-Key':token})
        miss=json.loads(connection.getresponse().read());connection.close()
        if miss['status']!='plain' or jobs()!=before_jobs or digest(cache_path)!=original:
            raise RuntimeError('Cache-only benchmark changed recording/cache state')
        receipt={'mode':'local cache-only helper; no recording or model inference; bounded sequential requests',
            'created_at':datetime.now(timezone.utc).isoformat(),'requests':count,'lines':len(lines),
            'startup_seconds':startup,'lookup_seconds':{'median':statistics.median(timings),
                'p95':sorted(timings)[math.ceil(.95*count)-1],'max':max(timings)},
            'peak_helper_working_set_bytes':usage_after['peak_working_set_bytes'],
            'helper_cpu_seconds_for_requests':usage_after['cpu_seconds']-usage_before['cpu_seconds']
                if usage_after['cpu_seconds'] is not None else None,
            'duration_requested':track['duration'],'cache_sha256':original,'cache_unchanged':True,
            'new_recording_refused':True,'python':sys.version,'site_packages_disabled':True,
            'serving_pid':health['process_id'],'owned_subprocess_pid':helper.pid,
            'serving_pid_verified':True,'interpreter':interpreter,
            'source_sha256':{name:digest(Path(__file__).with_name(name)) for name in ['benchmark_cache.py','core.py','server.py']}}
        output.parent.mkdir(parents=True,exist_ok=True)
        with output.open('x') as saved: json.dump(receipt,saved,indent=2);saved.write('\n')
        print(json.dumps({k:receipt[k] for k in ['requests','startup_seconds','lookup_seconds','peak_helper_working_set_bytes','cache_unchanged']}))
    finally:
        helper.terminate()
        try: helper.communicate(timeout=5)
        except subprocess.TimeoutExpired: helper.kill();helper.communicate(timeout=5)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['state','cache','output']: p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--requests',type=int,default=25)
    p.add_argument('--duration',type=float)
    args=p.parse_args()
    run(args.state,args.cache,args.output,args.requests,args.duration)
