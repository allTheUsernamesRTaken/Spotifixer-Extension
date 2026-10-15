"""Exact, memory-mapped access to the released VectorFst pronunciation graph.

OpenFST VectorFst normally materializes 134 million states (~13 GB resident).
This one-time bounded scan writes a state-offset index. Song preparation copies
only reachable arcs whose output is epsilon or one of the supplied lyric words.
All pronunciation paths and float32 weights for those words are retained.
No audio, estimated durations, or annotation files are inputs.
"""
import argparse
from collections import deque
from datetime import datetime,timezone
import hashlib
import json
import math
import mmap
from pathlib import Path
import struct
import time
import numpy as np

MAGIC=2125659606
OLABEL_SORTED=0x40000000
ARC=np.dtype([('input','<i4'),('output','<i4'),('weight','<f4'),('next','<i4')])


def digest(path):
    with Path(path).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()


def header(handle):
    if struct.unpack('<i',handle.read(4))[0]!=MAGIC:raise ValueError('Not an OpenFST file')
    names=[]
    for _ in range(2):
        n=struct.unpack('<i',handle.read(4))[0]
        if not 0<n<64:raise ValueError('Unsupported FST type length')
        names.append(handle.read(n).decode('ascii'))
    version,flags=struct.unpack('<ii',handle.read(8))
    properties,start,states,arcs=struct.unpack('<Qqqq',handle.read(32))
    if names!=['vector','standard'] or version!=2 or flags!=0 or not 0<=start<states<=200_000_000:
        raise ValueError('Only symbol-free VectorFst v2 / standard arcs are supported')
    return {'version':version,'properties':properties,'start':start,'states':states,'header_bytes':handle.tell()}


def _scan(source,offsets,first,last,position,header_bytes):
    for i in range(first,last):
        if position+3>len(source):raise ValueError('Truncated FST state')
        low,high=int(source[position+1]),int(source[position+2])
        if high!=0 or low>100_000_000:raise ValueError('Invalid FST arc count')
        offsets[i]=header_bytes+position*4
        position+=3+4*low
        if position>len(source):raise ValueError('FST arcs exceed source')
    return position


def build_index(source,directory,deadline=None,resume=False):
    source,directory=Path(source),Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    destination=directory/'offsets.npy';progress=directory/'progress.json';receipt=directory/'index.json'
    if receipt.exists():raise FileExistsError('A complete index already exists; preserved')
    tick=time.perf_counter();stat=source.stat()
    with source.open('rb') as f:info=header(f)
    if stat.st_size>6*1024**3 or (stat.st_size-info['header_bytes'])%4:
        raise ValueError('Unsupported graph size/layout')
    if deadline and time.time()>=deadline:raise TimeoutError('Work-period deadline')
    source_hash=digest(source)
    first,position=0,0
    if destination.exists():
        if not resume or not progress.exists():raise FileExistsError('Partial index exists; use --resume')
        prior=json.loads(progress.read_text())
        if prior['source_sha256']!=source_hash:raise ValueError('Partial index source changed')
        first,position=prior['next_state'],prior['next_word_position']
        offsets=np.lib.format.open_memmap(destination,mode='r+')
        if offsets.shape!=(info['states'],) or offsets.dtype!=np.dtype('<u8'):raise ValueError('Partial index layout changed')
    else:offsets=np.lib.format.open_memmap(destination,mode='w+',dtype='<u8',shape=(info['states'],))
    words=np.memmap(source,mode='r',dtype='<u4',offset=info['header_bytes'])
    scan=_scan
    if info['states']>1_000_000:
        from numba import njit
        scan=njit(cache=True)(_scan)
    for begin in range(first,info['states'],2_000_000):
        if deadline and time.time()>=deadline:raise TimeoutError('Work-period deadline; index resumable')
        end=min(info['states'],begin+2_000_000)
        position=scan(words,offsets,begin,end,position,info['header_bytes'])
        checkpoint={'source_sha256':source_hash,'next_state':end,'next_word_position':position}
        progress.write_text(json.dumps(checkpoint),encoding='utf-8')
        if end%20_000_000==0:print(json.dumps({'indexed_states':end,'total_states':info['states']}),flush=True)
    if position!=len(words):raise ValueError('Unexpected bytes after last FST state')
    offsets.flush();del offsets,words
    result={'schema':1,**info,'source':str(source.resolve()),'source_size':stat.st_size,'source_mtime_ns':stat.st_mtime_ns,
            'source_sha256':source_hash,'offsets_sha256':digest(destination),'offsets_size':destination.stat().st_size,
            'created_at':datetime.now(timezone.utc).isoformat(),'build_seconds':time.perf_counter()-tick,
            'mode':'one-time exact VectorFst state index; no pronunciation changes'}
    try:
        import psutil
        result['builder_memory']=psutil.Process().memory_info()._asdict()
    except ImportError:pass
    receipt.write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


class IndexedLexicon:
    def __init__(self,source,directory):
        self.source=Path(source);self.directory=Path(directory)
        self.info=json.loads((self.directory/'index.json').read_text())
        stat=self.source.stat()
        # The expensive full source/index hashes are recorded and verified at
        # setup. Local immutable model files use size/mtime checks per song.
        if stat.st_size!=self.info['source_size'] or stat.st_mtime_ns!=self.info['source_mtime_ns']:
            raise ValueError('Indexed pronunciation model changed; rebuild its index')
        index=self.directory/'offsets.npy'
        if index.stat().st_size!=self.info['offsets_size']:raise ValueError('Truncated state index')
        self.offsets=np.load(index,mmap_mode='r',allow_pickle=False)
        if self.offsets.dtype!=np.dtype('<u8') or self.offsets.shape!=(self.info['states'],):
            raise ValueError('Invalid state-index layout')
        self.handle=self.source.open('rb');self.data=mmap.mmap(self.handle.fileno(),0,access=mmap.ACCESS_READ)

    def close(self):
        self.offsets=None
        self.data.close();self.handle.close()

    def state(self,state):
        if not 0<=state<self.info['states']:raise ValueError('Invalid FST state')
        offset=int(self.offsets[state])
        if not self.info['header_bytes']<=offset<=len(self.data)-12:raise ValueError('Invalid state offset')
        final,count=struct.unpack_from('<fq',self.data,offset)
        if math.isnan(final) or count<0 or offset+12+16*count>len(self.data):raise ValueError('Malformed FST state')
        return final,np.ndarray((count,),dtype=ARC,buffer=self.data,offset=offset+12)

    def extract(self,word_ids,destination,max_states=2_000_000,deadline=None):
        tick=time.perf_counter();allowed=sorted({0,*map(int,word_ids)});allowed_set=set(allowed)
        if len(allowed)<2 or allowed[0]!=0:raise ValueError('Positive lyric word IDs required')
        mapping={self.info['start']:0};pending=deque([self.info['start']]);arcs_written=0
        destination=Path(destination);temporary=destination.with_suffix(destination.suffix+'.partial')
        if destination.exists() or temporary.exists():raise FileExistsError('Subset output already exists')
        with temporary.open('w+b') as out:
            out.write(struct.pack('<i',MAGIC))
            for label in [b'vector',b'standard']:out.write(struct.pack('<i',len(label))+label)
            out.write(struct.pack('<iiQq',2,0,0,0))
            count_position=out.tell();out.write(struct.pack('<qq',0,0))
            processed=0
            while pending:
                if processed%10000==0 and deadline and time.time()>=deadline:raise TimeoutError('Work-period deadline')
                state=pending.popleft();final,arcs=self.state(state)
                if len(arcs)>1024 and self.info['properties']&OLABEL_SORTED:
                    # searchsorted copies a strided field internally. Copy it
                    # once, rather than once for every lyric word/bound.
                    indices=[];outputs=np.ascontiguousarray(arcs['output'])
                    for word in allowed:
                        lo=int(np.searchsorted(outputs,word,'left'));hi=int(np.searchsorted(outputs,word,'right'))
                        if hi>lo:indices.extend(range(lo,hi))
                    selected=arcs[indices]
                elif len(arcs)>1024:
                    selected=arcs[np.isin(arcs['output'],allowed,kind='table')]
                else:selected=[arc for arc in arcs if int(arc['output']) in allowed_set]
                out.write(struct.pack('<fq',final,len(selected)))
                for arc in selected:
                    nextstate=int(arc['next'])
                    if not 0<=nextstate<self.info['states']:raise ValueError('Bad destination state')
                    if nextstate not in mapping:
                        if len(mapping)>=max_states:raise ValueError('Song pronunciation graph exceeds local state limit')
                        mapping[nextstate]=len(mapping);pending.append(nextstate)
                    out.write(struct.pack('<iifi',int(arc['input']),int(arc['output']),float(arc['weight']),mapping[nextstate]))
                    arcs_written+=1
                processed+=1
            out.seek(count_position);out.write(struct.pack('<qq',processed,arcs_written))
        del arcs,selected
        temporary.replace(destination)
        return {'mode':'exact subset of released NUS L.fst; epsilon and supplied-word arcs only',
                'source_sha256':self.info['source_sha256'],'index_sha256':self.info['offsets_sha256'],
                'word_ids':allowed[1:],'states':processed,'arcs':arcs_written,
                'output_sha256':digest(destination),'output_bytes':destination.stat().st_size,
                'extract_seconds':time.perf_counter()-tick}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--index',type=Path,required=True)
    p.add_argument('--deadline',type=float,required=True);p.add_argument('--resume',action='store_true')
    a=p.parse_args();print(json.dumps(build_index(a.source,a.index,a.deadline,a.resume)),flush=True)
