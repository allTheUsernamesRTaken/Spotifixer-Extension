"""Resumable public MUSDB18 acquisition, with sealed official test payloads.

Official record1117372 currently serves the educational-use archive publicly.
Do not substitute mirrors or defeat an access response. Test files stay zipped.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from time import time
from urllib.request import Request,urlopen
from data import HERE,atomic_json,sha256

URL='https://zenodo.org/records/1117372/files/musdb18.zip?download=1'
SIZE=4684228845
MD5='af06762477334799bfc5abf237648207'
ANNOTATIONS=HERE/'results/musdb-inventory-v1/train_lyrics.zip'


def acquire(args):
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    state_path=output/'acquisition.json';part=output/'musdb18.zip.part';complete=output/'musdb18.zip'
    contract={'url':URL,'expected_bytes':SIZE,'expected_md5':MD5,'source_sha256':sha256(__file__),
              'annotation_md5':'dc89e2175edb94eca26dd504a2eef1c7',
              'terms':'MUSDB18 educational use only; underlying per-track rights; annotation CC BY-NC-SA4.0, research only',
              'terms_urls':['https://zenodo.org/records/1117372','https://zenodo.org/records/3989267'],
              'storage_plan':'4.684GB archive plus up to2GB decoded train/dev mixture and original vocal PCM; retain >=6GiB free',
              'test_policy':'Official test audio remains zipped; no test lyric/word-reference download'}
    if hashlib.md5(ANNOTATIONS.read_bytes()).hexdigest()!=contract['annotation_md5']:
        raise ValueError('Training annotation checksum differs')
    if state_path.exists():
        state=json.loads(state_path.read_text())
        if state['contract']!=contract:raise ValueError('Changed source/plan; preserve old acquisition')
    else:
        state={'schema':1,'contract':contract,'status':'preparing','started_epoch':time()}
        shutil.copyfile(__file__,output/'acquire-source.py')
        shutil.copyfile(ANNOTATIONS,output/'train_lyrics.zip')
        shutil.copyfile(ANNOTATIONS.parent/'README.txt',output/'annotation-README.txt')
    def save():atomic_json(state_path,state)
    def guard(remaining=0):
        if time()>=args.deadline or shutil.disk_usage(output).free<6*1024**3+remaining:
            raise TimeoutError('Work-period deadline or acquisition headroom')
    if complete.exists():
        if state.get('status')!='complete' or complete.stat().st_size!=SIZE or sha256(complete)!=state['archive_sha256']:
            raise ValueError('Completed acquisition differs')
        print(json.dumps({'status':'complete','preserved':True}),flush=True);return
    offset=part.stat().st_size if part.exists() else 0
    if not 0<=offset<SIZE:raise ValueError('Unexpected partial file size')
    guard(SIZE-offset);state.update(status='downloading',pid=__import__('os').getpid(),received_bytes=offset);save()
    headers={'User-Agent':'Spotifixer-local-educational-research'}
    if offset:headers['Range']=f'bytes={offset}-'
    try:
        with urlopen(Request(URL,headers=headers),timeout=30) as response:
            if (offset and (response.status!=206 or not response.headers.get('Content-Range','').startswith(f'bytes {offset}-'))
                    or not offset and response.status!=200):
                raise ValueError('Server does not support the required safe public download/resume')
            announced=response.headers.get('Content-Length')
            if announced and int(announced)!=SIZE-offset:raise ValueError('Official archive length differs')
            reported=offset
            with part.open('ab' if offset else 'xb') as handle:
                while True:
                    guard()
                    raw=response.read(1024**2)
                    if not raw:break
                    if handle.tell()+len(raw)>SIZE:raise ValueError('Archive exceeds pinned size')
                    handle.write(raw)
                    if handle.tell()-reported>=256*1024**2:
                        reported=handle.tell();state.update(received_bytes=reported,updated_epoch=time());save()
                        print(json.dumps({'received_bytes':reported,'total_bytes':SIZE}),flush=True)
        if part.stat().st_size!=SIZE:raise ValueError('Incomplete archive, preserved for resume')
        state.update(status='verifying',received_bytes=SIZE);save()
        md5=hashlib.md5();digest=hashlib.sha256()
        with part.open('rb') as handle:
            while raw:=handle.read(4*1024**2):
                guard();md5.update(raw);digest.update(raw)
        if md5.hexdigest()!=MD5:raise ValueError('Official archive MD5 mismatch; preserve partial')
        part.replace(complete);state.update(status='complete',archive_sha256=digest.hexdigest(),finished_epoch=time());save()
        print(json.dumps({'status':'complete','received_bytes':SIZE,'archive_sha256':digest.hexdigest()}),flush=True)
    except Exception as error:
        state.update(status='stopped_preserved',error=f'{type(error).__name__}: {error}',
                     received_bytes=part.stat().st_size if part.exists() else 0);save();raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--deadline',type=float,required=True)
    acquire(parser.parse_args())
