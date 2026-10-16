"""Packet-only NUS feature worker protocol. Does not accept an audio file path."""
import json
import struct
import subprocess
from time import perf_counter,time
import numpy as np
from fit_transitions import HERE,ROOT,linux


def exact(handle,size):
    output = bytearray()
    while len(output)<size:
        chunk = handle.read(size-len(output))
        if not chunk: raise EOFError('Truncated bottleneck worker payload')
        output.extend(chunk)
    return bytes(output)


class Bottleneck:
    def __init__(self,raw,log,deadline,pdf_map=None,probe=None,frames=60):
        if deadline-time()<5: raise TimeoutError('Insufficient time for feature worker')
        if frames not in (24,60): raise ValueError('Only frozen24/60frame block sizes are supported')
        self.command = ['wsl','-d','Ubuntu-24.04','--','timeout','--signal=TERM','--kill-after=10s',str(min(1800,int(deadline-time()))),
                        'bash',linux(HERE/('launch_xent_phone.sh' if pdf_map else 'launch_bottleneck.sh')),linux(ROOT),linux(raw)]
        self.dimensions=40 if pdf_map else 256
        if pdf_map: self.command.extend([linux(pdf_map),linux(probe) if probe else '-',str(frames)])
        else: self.command.append(str(frames))
        self.log = log.open('w',encoding='utf-8')
        started = perf_counter()
        self.proc = subprocess.Popen(self.command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log)
        try:
            self.ready = json.loads(self.proc.stdout.readline())
            if self.ready.get('dimensions')!=self.dimensions or not self.ready.get('ready'): raise ValueError('Unexpected feature worker')
        except Exception:
            self.close(); raise
        self.load_seconds = perf_counter()-started
        self.frames,self.samples,self.finished = 0,0,False

    def push(self,pcm,finish=False):
        pcm = np.asarray(pcm,dtype=np.float32)
        if self.finished or pcm.ndim!=1 or len(pcm)>16000 or not np.isfinite(pcm).all() or ((len(pcm)==0)!=finish):
            raise ValueError('Invalid received PCM update')
        tick = perf_counter()
        self.proc.stdin.write(struct.pack('<I',len(pcm))+np.asarray(pcm*32768,dtype='<f4').tobytes())
        self.proc.stdin.flush()
        header = json.loads(self.proc.stdout.readline())
        self.samples += len(pcm)
        frames = header['frames']
        if header['first_frame']!=self.frames or type(frames)!=int or not 0<=frames<=100 or abs(header['prefix_end']-self.samples/16000)>1e-9:
            raise ValueError('Invalid received feature clock/payload bounds')
        values = np.frombuffer(exact(self.proc.stdout,frames*self.dimensions*4),dtype='<f4').copy().reshape(frames,self.dimensions)
        if not np.isfinite(values).all(): raise ValueError('Nonfinite model features')
        self.frames += frames
        self.finished = finish
        if finish:
            self.proc.stdin.close(); self.proc.wait(timeout=15)
            if self.proc.returncode: raise RuntimeError('Feature worker failed')
        return values,{**header,'measured_roundtrip_seconds':perf_counter()-tick}

    def close(self):
        if getattr(self,'proc',None) is not None and self.proc.poll() is None:
            # Closing input lets the owned worker exit and release its inherited
            # Linux lock; do not leave an orphan by killing only the WSL client.
            try:
                self.proc.stdin.close(); self.proc.wait(timeout=10)
            except (BrokenPipeError,subprocess.TimeoutExpired):
                self.proc.kill(); self.proc.wait(timeout=15)
        if getattr(self,'log',None): self.log.close()

    def __enter__(self): return self
    def __exit__(self,*args): self.close()
