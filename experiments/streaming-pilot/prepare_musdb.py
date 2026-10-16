"""Prepare six exact MUSDB mixtures/sections using public ZIP byte ranges.

This obtains an audit sample without waiting for the whole4.7GB archive. Reads
only the ZIP directory and selected train members, never official test payloads.
Section times are coarse manual annotation, not sung-word boundaries.
"""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import time
from urllib.request import Request,urlopen
import wave
import zipfile
from acquire_musdb import URL,SIZE,ANNOTATIONS
from data import HERE,ROOT,atomic_json,sha256
sys.path.insert(0,str(ROOT))
from local_sync.resources import ffmpeg


def artist_key(name):
    artist=name.split(' - ',1)[0].casefold()
    artist=re.split(r'\s+feat\.?\s+',artist)[0]
    return re.sub(r'[^a-z0-9]','',re.sub(r'\([^)]*\)','',artist))


def sections(raw):
    text=raw.decode('utf-8-sig');rows=[]
    for number,line in enumerate(text.splitlines(),1):
        if not line.strip():continue
        flagged=line.lstrip().startswith('*')
        body=line.lstrip()[1:].lstrip() if flagged else line.strip()
        match=re.fullmatch(r'(\d+):(\d{2})\s+(\d+):(\d{2})\s+([abcd])\s*(.*)',body)
        if not match or int(match[2])>=60 or int(match[4])>=60:
            raise ValueError(f'Unsupported section syntax on line{number}')
        start,end=int(match[1])*60+int(match[2]),int(match[3])*60+int(match[4])
        if start>=end or rows and start<rows[-1]['start']:
            raise ValueError(f'Invalid section clock on line{number}')
        words=match[6].strip();kind=match[5]
        rows.append({'index':len(rows),'start':start,'end':end,'vocals':kind,'text':words,
                     'ambiguity_flag':flagged or '*' in words,
                     'clean_ctc_candidate':kind in ('a','b') and not flagged and '*' not in words and bool(words),
                     'label_status':'author_transcribed_section_not_exact_sung_boundaries'})
    if not rows:raise ValueError('Empty annotated song')
    return rows


class RangeFile(io.RawIOBase):
    """ZIP's seek/read interface over strictly checked public HTTP ranges."""
    def __init__(self,deadline):
        self.position=0;self.deadline=deadline;self.bytes=0;self.requests=0;self.etag=None
        self.tail=self.fetch(max(0,SIZE-65536),SIZE)

    def fetch(self,left,right):
        if time()>=self.deadline:raise TimeoutError('Work-period deadline')
        if not 0<=left<right<=SIZE or right-left>128*1024**2:raise ValueError('Unexpected ZIP read extent')
        headers={'User-Agent':'Spotifixer-local-educational-research','Range':f'bytes={left}-{right-1}'}
        with urlopen(Request(URL,headers=headers),timeout=45) as response:
            if response.status!=206 or response.headers.get('Content-Range')!=f'bytes {left}-{right-1}/{SIZE}':
                raise ValueError('Server did not honor exact public byte range; no whole-file fallback')
            etag=response.headers.get('ETag')
            if self.etag is not None and etag!=self.etag:raise ValueError('Remote ZIP version changed')
            self.etag=etag;raw=response.read(right-left+1)
        if len(raw)!=right-left:raise ValueError('Incomplete/excess ZIP range')
        self.bytes+=len(raw);self.requests+=1;return raw

    def seek(self,offset,whence=0):
        new=offset if whence==0 else self.position+offset if whence==1 else SIZE+offset if whence==2 else -1
        if not 0<=new<=SIZE:raise ValueError('ZIP seek out of bounds')
        self.position=new;return new

    def tell(self):return self.position

    def read(self,count=-1):
        right=SIZE if count<0 else min(SIZE,self.position+count)
        if right==self.position:return b''
        if self.position>=SIZE-len(self.tail):raw=self.tail[self.position-(SIZE-len(self.tail)):right-(SIZE-len(self.tail))]
        else:raw=self.fetch(self.position,right)
        self.position=right;return raw


def prepare(args):
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    if shutil.disk_usage(output).free<7*1024**3:raise ValueError('Insufficient headroom for bounded six-song audit')
    shutil.copyfile(__file__,output/'prepare-source.py')
    archive=RangeFile(args.deadline) if args.archive is None else None
    if args.archive is not None:
        receipt=json.loads(args.archive.with_name('acquisition.json').read_text())
        if (receipt.get('status')!='complete' or args.archive.stat().st_size!=SIZE
                or sha256(args.archive)!=receipt['archive_sha256']):raise ValueError('Expected checksum-verified official archive')
    with zipfile.ZipFile(archive if archive is not None else args.archive) as zipped,zipfile.ZipFile(ANNOTATIONS) as annotation:
        entries={row.filename:row for row in zipped.infolist() if row.filename.endswith('.mp4') and not row.filename.startswith('__MACOSX/')}
        test=[name for name in entries if name.startswith('test/')]
        test_artists={artist_key(Path(name).stem) for name in test}
        candidates=[]
        for name in annotation.namelist():
            if name.startswith('__MACOSX/') or not name.endswith('.txt'):continue
            title=Path(name).stem;member='train/'+title+'.stem.mp4'
            if member not in entries:member='train/'+title+'.mp4'
            if member not in entries:continue
            if artist_key(title) in test_artists:continue
            candidates.append({'title':title,'artist_key':artist_key(title),'annotation':name,'member':member})
        rank=lambda value:hashlib.sha256(('spotifixer-musdb-human-v1:'+value).encode()).hexdigest()
        artists=sorted({row['artist_key'] for row in candidates},key=rank);valid=set(artists[:10])
        for row in candidates:row['split']='valid' if row['artist_key'] in valid else 'train'
        selected=[]
        for split,limit in [('train',4),('valid',2)]:
            seen=set()
            for row in sorted((r for r in candidates if r['split']==split),key=lambda r:rank(r['title'])):
                if row['artist_key'] in seen:continue
                selected.append(row);seen.add(row['artist_key'])
                if len(seen)==limit:break
        if len(selected)!=6 or len(test)!=50:raise ValueError('Unexpected official inventory')
        if args.all:
            if args.archive is None:raise ValueError('Full-source preparation requires local verified archive; avoid duplicate ranged acquisition')
            selected=sorted(candidates,key=lambda r:rank(r['title']))
            if args.reuse:
                prior=json.loads((args.reuse/'manifest.json').read_text())
                if prior.get('status')!='complete':raise ValueError('Full-corpus audit binding requires completed source sample')
                by_member={r['member']:r for r in selected}
                exposed=[by_member[r['member']] for r in prior['selected']]
                selected=exposed+[r for r in selected if r['member'] not in {s['member'] for s in exposed}]
        state={'schema':1,'status':'running','source_sha256':sha256(__file__),
               'annotation_archive_sha256':sha256(ANNOTATIONS),'audio_url':URL,'audio_etag':archive.etag if archive is not None else None,
               'local_archive_sha256':receipt['archive_sha256'] if args.archive is not None else None,
               'test_identities':test,'test_policy':'Directory metadata only; no official test payload or lyric reference read',
               'split_policy':'Exclude normalized test artists including feat/parentheses aliases; hash artist names for10dev artists before label reads; unknown aliases remain a risk',
               'plan':candidates,'selected':selected,'songs':[],
               'reuse_manifest_sha256':sha256(args.reuse/'manifest.json') if args.reuse else None}
        reused=json.loads((args.reuse/'manifest.json').read_text()) if args.reuse else None
        if reused and reused['audio_url']!=URL:raise ValueError('Reuse source differs')
        if args.all and reused:
            state['listening_audit_binding']={'manifest_sha256':sha256(args.reuse/'manifest.json'),
                'songs':{r['id']:{'member':r['member'],'split':r['split'],'hashes':r['hashes']} for r in reused['songs']}}
        atomic_json(output/'manifest.json',state)
        for index,row in enumerate(selected,1):
            if time()>=args.deadline or shutil.disk_usage(output).free<6*1024**3:raise TimeoutError('Deadline/headroom')
            directory=output/f'musdb{index:02}';directory.mkdir()
            raw=annotation.read(row['annotation']);labels=sections(raw)
            (directory/'sections.txt').write_bytes(raw);atomic_json(directory/'sections.json',labels)
            # ZipExtFile verifies the member CRC when fully read; whole-archive
            # MD5 is not claimed verified by this partial acquisition.
            previous=next((r for r in reused['songs'] if r['member']==row['member']),None) if reused else None
            if previous:
                if previous['member_crc32']!=entries[row['member']].CRC:raise ValueError('Reuse member CRC differs')
                for name in ('source.mp4','audio.wav','original-vocals.wav'):
                    path=args.reuse/previous['directory']/name
                    if sha256(path)!=previous['hashes'][name]:raise ValueError('Reuse media changed')
                    shutil.copyfile(path,directory/name)
            else:
                media=zipped.read(row['member']);(directory/'source.mp4').write_bytes(media)
                del media
                subprocess.run([ffmpeg(),'-hide_banner','-loglevel','error','-i',str(directory/'source.mp4'),
                    '-map','0:0','-ar','16000','-ac','1','-c:a','pcm_s16le',str(directory/'audio.wav'),
                    '-map','0:4','-ar','16000','-ac','1','-c:a','pcm_s16le',str(directory/'original-vocals.wav')],check=True,timeout=180)
            durations=[]
            for name in ('audio.wav','original-vocals.wav'):
                with wave.open(str(directory/name)) as handle:durations.append(handle.getnframes()/16000)
            if abs(durations[0]-durations[1])>.001 or max(r['end'] for r in labels)>durations[0]+1.:
                raise ValueError('Source streams/annotation duration differ')
            state['songs'].append({**row,'id':directory.name,'directory':directory.name,
                'duration_seconds':durations[0],'section_counts':dict(Counter(r['vocals'] for r in labels)),
                'clean_ctc_candidates':sum(r['clean_ctc_candidate'] for r in labels),
                'hashes':{p.name:sha256(p) for p in directory.iterdir()},'member_crc32':entries[row['member']].CRC,
                'manual_listening_review':'pending','automatic_alignment_applied':False})
            atomic_json(output/'manifest.json',state)
            print(json.dumps({'prepared':directory.name,'split':row['split'],'duration':durations[0]}),flush=True)
        state.update(status='complete',received_bytes=archive.bytes if archive is not None else 0,http_requests=archive.requests if archive is not None else 0)
        atomic_json(output/'manifest.json',state)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--deadline',type=float,required=True)
    parser.add_argument('--reuse',type=Path)
    parser.add_argument('--archive',type=Path)
    parser.add_argument('--all',action='store_true')
    prepare(parser.parse_args())
