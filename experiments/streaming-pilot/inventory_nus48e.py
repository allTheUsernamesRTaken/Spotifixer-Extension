"""Small public corpus inventory: manual sung labels and WAV headers only.

Freeze singer split before running this. No full audio download, model fitting,
spoken annotations or final-test assets. Public files linked by the authors.
"""
import argparse
from collections import Counter
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import re
import shutil
from time import time
import wave
import requests
from data import HERE,atomic_json,sha256
from nus48e import parse_annotations


class Listing(HTMLParser):
    def __init__(self):super().__init__();self.rows=[]
    def handle_starttag(self,tag,attrs):
        values=dict(attrs)
        if 'data-id' in values and 'data-tooltip' in values:
            identity=values['data-id']
            if not re.fullmatch(r'[A-Za-z0-9_-]{10,100}',identity):raise ValueError('Invalid public file identity')
            self.rows.append({'id':identity,'name':values['data-tooltip']})


def fetch_bytes(session,url,limit,params=None,truncate=False):
    with session.get(url,params=params,timeout=30,stream=True) as response:
        response.raise_for_status()
        # Public Drive HTML is often gzip encoded. Limits apply to decoded
        # metadata, not compressed wire bytes; audio headers may be truncated.
        data=response.raw.read(limit+int(not truncate),decode_content=True)
        if not truncate and len(data)>limit:raise ValueError('Unexpectedly large metadata response')
        return data,dict(response.headers)


def inventory(args):
    if time()>=args.deadline:raise TimeoutError('Work-period deadline')
    args.output.mkdir(exist_ok=False,parents=True)
    source=args.output/'source';source.mkdir()
    for name in ('inventory_nus48e.py','nus48e.py'):shutil.copyfile(HERE/name,source/name)
    shutil.copyfile(args.selection,args.output/'selection.json')
    selection=json.loads(args.selection.read_text())
    identities=[r['id'] for split in ('train','valid') for r in selection[split]]
    if len(identities)!=12 or len(set(identities))!=12 or len(selection['train'])!=9:
        raise ValueError('Expected frozen9train/3dev singer metadata, no identity overlap')
    report={'schema':1,'status':'running','selection_sha256':sha256(args.selection),
        'method':'public author-linked NUS48E sung labels; no spoken automatic annotation or teacher labels',
        'provenance':'https://smcnus.comp.nus.edu.sg/archive/pdf/2012-2013/2013_05-Pub-NUS-48E.pdf sectionIII.B',
        'access':'author-linked public Drive, README research-only/citation terms; no sign-in or access restriction bypass',
        'owner_listening_review':False,'final_test_payloads_opened':False,
        'metadata_cache':str(args.cache.resolve()) if args.cache else None,
        'annotation_policy':'Original times preserved. All overlaps flagged and shared frame centers excluded from loss; zero-duration phone neighborhoods masked. Word markers have no acoustic class; unannotated gaps remain unknown.',
        'source_sha256':{p.name:sha256(p) for p in source.iterdir()},'songs':[],'errors':[]}
    session=requests.Session()
    def get(url,path,params=None,header=False):
        if time()>=args.deadline:raise TimeoutError('Work-period deadline')
        if shutil.disk_usage(args.output).free<5*1024**3:raise OSError('Preserve storage headroom')
        if args.cache:
            cached=args.cache/path.relative_to(args.output)
            if cached.is_file():
                data=cached.read_bytes();path.write_bytes(data);return data,{}
        limit=65536 if header else 2*1024**2
        data,headers=fetch_bytes(session,url,limit,params,header)
        path.write_bytes(data)
        return data,headers
    def folder(identity,path):
        data,_=get('https://drive.google.com/drive/folders/'+identity,path)
        parser=Listing();parser.feed(data.decode('utf-8'))
        rows=list({r['id']:r for r in parser.rows}.values())
        if not rows:raise ValueError('No public listing; do not bypass access')
        return rows
    for split in ('train','valid'):
        for subject in selection[split]:
            name=subject['name'].removesuffix(' Shared folder')
            if not re.fullmatch('[A-Z]{4}',name):raise ValueError('Unexpected singer metadata')
            directory=args.output/name;directory.mkdir()
            try:
                children=folder(subject['id'],directory/'singer-folder.html')
                singing=[r for r in children if r['name']=='sing Shared folder']
                if len(singing)!=1:raise ValueError('Missing unique sung folder')
                entries=folder(singing[0]['id'],directory/'singing-folder.html')
                pairs={}
                for entry in entries:
                    match=re.fullmatch(r'(\d\d)\.(txt Text|wav Audio)',entry['name'])
                    if not match:raise ValueError('Unexpected source file naming')
                    stem=match[1];kind=match[2][:3]
                    if kind in pairs.setdefault(stem,{}):raise ValueError('Duplicate source file')
                    pairs[stem][kind]=entry['id']
                if len(pairs)!=4 or any(set(p)!=set(('wav','txt')) for p in pairs.values()):raise ValueError('Expected four exact basename pairs')
                for stem,pair in sorted(pairs.items()):
                    text,_=get('https://drive.google.com/uc',directory/(stem+'.txt'),{'export':'download','id':pair['txt']})
                    header,headers=get('https://drive.google.com/uc',directory/(stem+'-wav-header.bin'),{'export':'download','id':pair['wav']},True)
                    with wave.open(io.BytesIO(header)) as handle:
                        rate,channels,width,frames=handle.getframerate(),handle.getnchannels(),handle.getsampwidth(),handle.getnframes()
                    rows=parse_annotations(text.decode('utf-8-sig'),frames/rate)
                    report['songs'].append({'id':name+'-'+stem,'singer':name,'composition_id':stem,'split':split,
                        'source_files':pair,'annotation_sha256':sha256(directory/(stem+'.txt')),'header_sha256':sha256(directory/(stem+'-wav-header.bin')),
                        'content_length':int(headers['Content-Length']) if headers.get('Content-Length') else None,
                        'riff_bytes':int.from_bytes(header[4:8],'little')+8 if header[:4]==b'RIFF' else None,
                        'rate':rate,'channels':channels,'sample_bytes':width,'frames':frames,'duration_seconds':frames/rate,
                        'phone_intervals':len(rows),'last_annotation_end':rows[-1]['end'],
                        'annotation_flags':dict(Counter(flag for row in rows for flag in row['flags'])),
                        'phone_counts':dict(Counter(row['phone'] for row in rows))})
                    atomic_json(args.output/'manifest.json',report)
            except Exception as error:
                report['errors'].append({'singer':name,'error':str(error)})
            atomic_json(args.output/'manifest.json',report)
            print(json.dumps({'singer':name,'songs_inventoried':len(report['songs']),'errors':len(report['errors'])}),flush=True)
    report['status']='complete' if len(report['songs'])==48 and not report['errors'] else 'needs_source_review'
    report['estimated_original_audio_bytes']=sum(max(r['riff_bytes'] or 0,r['content_length'] or 0,r['frames']*r['channels']*r['sample_bytes']) for r in report['songs'])
    report['estimated_16k_mono_pcm_bytes']=sum(round(r['duration_seconds']*16000)*2 for r in report['songs'])
    atomic_json(args.output/'manifest.json',report)
    print(json.dumps({k:report[k] for k in ('status','estimated_original_audio_bytes','estimated_16k_mono_pcm_bytes','errors')}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--cache',type=Path,help='Reuse preserved public metadata from a prior attempt; missing files fetched normally')
    parser.add_argument('--deadline',type=float,required=True);inventory(parser.parse_args())
