"""Inspect public CSD ZIP metadata and three label examples without full audio.

Original source: KAIST Children's Song Dataset v1.1, Zenodo4916302. Note/syllable
times are human-refined, not individual phone-time labels. No training here.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
from time import time
from urllib.request import Request,urlopen
import zipfile
from data import atomic_json,sha256
from recovery import utc_now


class PublicRangeFile(io.RawIOBase):
    def __init__(self,url,size,deadline,max_bytes=32*1024**2):
        self.url=url;self.size=size;self.deadline=deadline;self.max_bytes=max_bytes
        self.position=0;self.bytes=0;self.requests=0;self.etag=None
        self.tail=self.fetch(max(0,size-65536),size)

    def fetch(self,left,right):
        if time()>=self.deadline:raise TimeoutError('Work-period deadline')
        if not 0<=left<right<=self.size or right-left>min(128*1024**2,self.max_bytes) or self.bytes+right-left>self.max_bytes:
            raise ValueError('Bounded source inspection/acquisition exceeded its estimated byte budget; no full-archive fallback')
        request=Request(self.url,headers={'User-Agent':'Spotifixer-local-educational-research','Range':f'bytes={left}-{right-1}'})
        with urlopen(request,timeout=30) as response:
            if response.status!=206 or response.headers.get('Content-Range')!=f'bytes {left}-{right-1}/{self.size}':
                raise ValueError('Public source did not honor exact byte range')
            etag=response.headers.get('ETag')
            if self.etag is not None and self.etag!=etag:raise ValueError('Remote archive version changed')
            self.etag=etag;raw=response.read(right-left+1)
        if len(raw)!=right-left:raise ValueError('Truncated/excess public range')
        self.bytes+=len(raw);self.requests+=1;return raw

    def seek(self,offset,whence=0):
        value=offset if whence==0 else self.position+offset if whence==1 else self.size+offset if whence==2 else -1
        if not 0<=value<=self.size:raise ValueError('ZIP seek outside pinned archive')
        self.position=value;return value

    def tell(self):return self.position

    def read(self,count=-1):
        right=self.size if count<0 else min(self.size,self.position+count)
        if right==self.position:return b''
        start=self.size-len(self.tail)
        raw=self.tail[self.position-start:right-start] if self.position>=start else self.fetch(self.position,right)
        self.position=right;return raw


def inspect(args):
    if time()>=args.deadline:raise TimeoutError('Work-period deadline')
    args.output.mkdir(parents=True,exist_ok=False)
    if shutil.disk_usage(args.output).free<5*1024**3:raise OSError('Preserve5GiB operating headroom')
    shutil.copyfile(__file__,args.output/'inspect-source.py')
    with urlopen(Request('https://zenodo.org/api/records/4916302',headers={'User-Agent':'Spotifixer-local-educational-research'}),timeout=30) as response:
        raw=response.read(2*1024**2+1)
    if len(raw)>2*1024**2:raise ValueError('Unexpected metadata size')
    (args.output/'zenodo-record.json').write_bytes(raw);record=json.loads(raw)
    asset=next(row for row in record['files'] if row['key']=='CSD.zip')
    archive=PublicRangeFile(asset['links']['self'],asset['size'],args.deadline)
    with zipfile.ZipFile(archive) as zipped:
        members=[info for info in zipped.infolist() if not info.is_dir() and '__MACOSX' not in info.filename]
        inventory=[{'path':info.filename,'bytes':info.file_size,'compressed_bytes':info.compress_size,'CRC32':info.CRC} for info in members]
        atomic_json(args.output/'zip-index.json',inventory)
        english=[info for info in members if 'english' in [part.casefold() for part in Path(info.filename).parts]]
        audio=[info for info in english if info.filename.lower().endswith('.wav')]
        if not audio:raise ValueError('No English source recordings in pinned archive')
        rank=lambda value:hashlib.sha256(('spotifixer-csd-format-v1:'+value).encode()).hexdigest()
        chosen=[];compositions=set()
        for info in sorted(audio,key=lambda info:rank(Path(info.filename).stem)):
            stem=Path(info.filename).stem;composition=stem[:-1] if stem[-1:] in ('a','b') else stem
            if composition in compositions:continue
            chosen.append(stem);compositions.add(composition)
            if len(chosen)==3:break
        samples={};labels=args.output/'label-examples';labels.mkdir()
        for info in english:
            path=Path(info.filename)
            if path.suffix.lower()=='.wav' or not (path.stem in chosen or path.name=='metadata.json'):continue
            if info.file_size>2*1024**2:raise ValueError('Unexpected label member size')
            target=labels/path
            if not target.resolve().is_relative_to(labels.resolve()):raise ValueError('Unsafe source member path')
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(zipped.read(info))
            samples[info.filename]={'sha256':sha256(target),'bytes':info.file_size}
    report={'schema':1,'status':'complete','recorded_at':utc_now(),'source':'https://zenodo.org/records/4916302',
        'source_sha256':sha256(Path(__file__)),'source_archive':asset,'license_metadata':record['metadata'].get('license'),
        'english_recordings':len(audio),'english_WAV_bytes':sum(info.file_size for info in audio),
        'example_recording_ids':chosen,'label_samples':samples,'archive_bytes_received':archive.bytes,'range_requests':archive.requests,
        'etag':archive.etag,'whole_archive_checksum_verified':False,'no_audio_members_extracted':True,
        'limits':'ZIP CRC32 checked for each extracted label; member SHA256 retained; whole-archive checksum recorded only;50English compositions/two keys/one singer per author, not100independent songs; manual note/syllable times are not phone boundaries or new listening certification'}
    atomic_json(args.output/'inspection.json',report);print(json.dumps({key:report[key] for key in ('status','english_recordings','english_WAV_bytes','example_recording_ids','archive_bytes_received','range_requests')}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--deadline',type=float,required=True);inspect(parser.parse_args())
