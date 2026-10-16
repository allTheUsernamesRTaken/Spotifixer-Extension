"""Small paired-audio source supplement; supplied karaoke timing, no teachers.

Reserve Jonathan Coulton before opening any of his chart bodies/licenses/audio.
All other material remains unreviewed candidates, never automatic ground truth.
The frozen text archive was acquired separately; preserve it and every attempt.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import time
from urllib.parse import quote,unquote
from urllib.request import Request,urlopen
import wave
import zipfile
from data import HERE,ROOT,atomic_json,sha256
from ultrastar import parse
sys.path.insert(0,str(ROOT))
from local_sync.resources import ffmpeg

TEXT_PIN='551567850d7e68bdd41dc4e098449c117c90944e'
MEDIA_PIN='c9246c799050acec96a03183df4b85493d283d51'
ARCHIVE=HERE/'results/cc-inventory-v1/metadata.zip'


def build(args):
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    def guard():
        if time()>=args.deadline or shutil.disk_usage(output).free<6*1024**3:
            raise TimeoutError('Work-period deadline/headroom')
    def fetch(url,path,limit):
        guard()
        with urlopen(Request(url,headers={'User-Agent':'Spotifixer-local-research'}),timeout=30) as response:
            raw=response.read(limit+1)
        if len(raw)>limit:raise ValueError('Unexpected source size')
        path.write_bytes(raw);return raw
    guard();shutil.copyfile(__file__,output/'prepare-source.py')
    with zipfile.ZipFile(ARCHIVE) as archive:
        paths=sorted(name for name in archive.namelist() if name.endswith('/song.txt'))
        plan=[]
        for path in paths:
            package=path.rsplit('/',2)[-2];artist=package.split(' - ',1)[0]
            split='test_reserved' if artist=='Jonathan Coulton' else 'valid' if artist=='Steven Dunston' else 'train'
            plan.append({'package':package,'artist':artist,'split':split,'archive_path':path})
        if Counter(row['split'] for row in plan)!={'train':5,'valid':1,'test_reserved':2}:
            raise ValueError('Pinned source inventory differs')
        state={'schema':1,'text_commit':TEXT_PIN,'media_commit':MEDIA_PIN,
               'archive_sha256':sha256(ARCHIVE),'source_sha256':sha256(__file__),
               'split_rule':'Fixed by artist names before chart bodies consumed; all Jonathan Coulton reserved',
               'test_policy':'Archive downloaded but reserved bodies/licenses/audio not opened/acquired by this builder',
               'label_status':'supplied community karaoke; exact co-packaging checked, listening accuracy unverified',
               'plan':plan,'songs':[],'status':'running'}
        atomic_json(output/'manifest.json',state)
        for index,row in enumerate(plan,1):
            if row['split']=='test_reserved':continue
            guard();directory=output/f'cc{index:02}';directory.mkdir()
            source_path='Creative Commons/'+row['package']
            base='https://raw.githubusercontent.com/UltraStar-Deluxe/songs/'+MEDIA_PIN+'/'+quote(source_path)+'/'
            try:
                raw=archive.read(row['archive_path']);(directory/'stream-chart.txt').write_bytes(raw)
                chart=parse(raw.decode('utf-8-sig'))
                if chart['headers'].get('LANGUAGE','').casefold() not in ('english','englisch'):
                    raise ValueError('Not explicitly English')
                media_chart=fetch(base+'song.txt',directory/'package-chart.txt',512*1024)
                packaged=parse(media_chart.decode('utf-8-sig'))
                if chart['notes']!=packaged['notes'] or chart['phrases']!=packaged['phrases']:
                    raise ValueError('Linked repository chart timings/text differ at frozen media commit')
                if any(chart['headers'].get(key)!=packaged['headers'].get(key) for key in ('TITLE','ARTIST','BPM','GAP')):
                    raise ValueError('Linked recording/chart identity or clock differs')
                license_raw=fetch(base+'license.txt',directory/'license.txt',512*1024)
                license_text=license_raw.decode('utf-8-sig',errors='replace')
                licenses=sorted(set(re.findall(r'https?://creativecommons.org/licenses/[^\s<>]+',license_text)))
                if not licenses:raise ValueError('Missing explicit package license URL')
                media_name=packaged['headers'].get('MP3','')
                if media_name not in ('audio.mp3','audio.ogg','song.mp3'):raise ValueError('Unsupported co-packaged audio name')
                media_url=base+media_name
                stream_url=chart['headers'].get('MP3','')
                expected='https://raw.githubusercontent.com/UltraStar-Deluxe/songs/master/'+quote(source_path)+'/'+media_name
                if unquote(stream_url)!=unquote(expected):raise ValueError('Streaming chart does not reference exact co-packaged audio')
                media=directory/media_name;fetch(media_url,media,32*1024**2)
                pcm=directory/'audio.wav'
                subprocess.run([ffmpeg(),'-hide_banner','-loglevel','error','-i',str(media),
                                '-ar','16000','-ac','1','-c:a','pcm_s16le',str(pcm)],check=True,timeout=120)
                with wave.open(str(pcm)) as handle:duration=handle.getnframes()/16000
                if chart['notes'][-1]['end']>duration+.05:raise ValueError('Chart extends past recording')
                atomic_json(directory/'converted.json',chart)
                state['songs'].append({**row,'id':directory.name,'status':'prepared_unreviewed',
                    'title':chart['headers']['TITLE'],'headers':chart['headers'],'duration_seconds':duration,
                    'phrases':len(chart['phrases']),'media_url':media_url,'license_urls':licenses,
                    'directory':directory.relative_to(output).as_posix(),
                    'hashes':{p.name:sha256(p) for p in directory.iterdir() if p.is_file()},
                    'automatic_alignment_applied':False,'manual_accuracy_verified':False})
            except Exception as error:
                state['songs'].append({**row,'status':'rejected_preserved','error':str(error)})
            atomic_json(output/'manifest.json',state)
        state.update(status='complete',counts=dict(Counter(row['status'] for row in state['songs'])),
                     output_bytes=sum(p.stat().st_size for p in output.rglob('*') if p.is_file()))
        atomic_json(output/'manifest.json',state)
    print(json.dumps({key:state[key] for key in ('status','counts','output_bytes')}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--deadline',type=float,required=True)
    build(parser.parse_args())
