"""Exact bounded resumable local acquisition, no checkpoint execution."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
from time import time,sleep
import requests
from prepare_muljam import HERE,atomic_json,sha256
from inspect_sofa import MODEL

SIZE=1218211678
EXPECTED='f75a1722b06087d6152f538b8b2cab5205cb089d053cdcbc46d3e73d393fb6f8'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deadline',type=float,required=True)
    args=parser.parse_args()
    output=HERE/'results/sofa-assets-v1'; output.mkdir(parents=True,exist_ok=True)
    target=output/'combined.ckpt'; partial=output/'combined.ckpt.part'; ledger=output/'download.json'
    if target.exists():
        if target.stat().st_size!=SIZE or sha256(target)!=EXPECTED: raise ValueError('Preserve unexpected existing checkpoint')
        print('Exact checkpoint already present',flush=True); return
    manifest=json.loads(ledger.read_text()) if ledger.exists() else {'status':'running','expected_bytes':SIZE,'expected_sha256':EXPECTED,
        'revision':MODEL,'transferred_bytes':0,'attempts':[],'source_sha256':sha256(__file__)}
    if manifest['expected_sha256']!=EXPECTED or manifest['revision']!=MODEL: raise ValueError('Acquisition identity changed')
    for attempt in range(4):
        offset=partial.stat().st_size if partial.exists() else 0
        if offset>SIZE: raise ValueError('Preserve oversized partial')
        if time()>=args.deadline or shutil.disk_usage(output).free<SIZE-offset+3*1024**3: raise TimeoutError('Acquisition deadline/free disk')
        if offset==SIZE: break
        # A new query avoids reusing an expired signed CDN redirect on resume.
        url=f'https://huggingface.co/Silasimo/SOFA-combined/resolve/{MODEL}/combined.ckpt?download=true&attempt={int(time())}'
        record={'started_epoch':time(),'offset':offset}; manifest['attempts'].append(record); atomic_json(ledger,manifest)
        try:
            response=requests.get(url,headers={'Range':f'bytes={offset}-'} if offset else {},stream=True,timeout=(20,45))
            response.raise_for_status()
            if offset:
                match=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',response.headers.get('Content-Range',''))
                if response.status_code!=206 or not match or tuple(map(int,match.groups()))!=(offset,SIZE-1,SIZE):
                    raise ValueError('Resume requires exact Content-Range/total')
            elif response.status_code!=200 or int(response.headers.get('Content-Length',SIZE))!=SIZE:
                raise ValueError('Unexpected full checkpoint response size/status')
            saved=offset; checkpoint_at=saved
            with partial.open('ab') as handle:
                for chunk in response.iter_content(1024**2):
                    if time()>=args.deadline: raise TimeoutError('Acquisition deadline')
                    manifest['transferred_bytes']+=len(chunk)
                    if manifest['transferred_bytes']>int(1.3*1024**3) or saved+len(chunk)>SIZE:
                        raise ValueError('Acquisition bytes cap exceeded; preserve all inputs')
                    handle.write(chunk); saved+=len(chunk)
                    if saved-checkpoint_at>=64*1024**2:
                        record['saved_bytes']=saved; atomic_json(ledger,manifest)
                        print(json.dumps({'saved_bytes':saved,'total':SIZE,'transferred_bytes':manifest['transferred_bytes']}),flush=True)
                        checkpoint_at=saved
            record.update(status='complete transfer',saved_bytes=saved)
            if saved!=SIZE: raise IOError('Truncated checkpoint transfer')
            atomic_json(ledger,manifest); break
        except Exception as error:
            record.update(status='failed',error=f'{type(error).__name__}: {error}')
            atomic_json(ledger,manifest)
            if isinstance(error,(ValueError,TimeoutError)) or attempt==3: raise
            sleep(min(4,attempt+1))
    if partial.stat().st_size!=SIZE or sha256(partial)!=EXPECTED: raise ValueError('Checkpoint checksum/length mismatch; preserve partial')
    partial.replace(target)
    manifest.update(status='complete',checkpoint_sha256=EXPECTED,checkpoint_bytes=SIZE,deadline_epoch=args.deadline)
    atomic_json(ledger,manifest)
    print(json.dumps({'status':'complete','checkpoint_bytes':SIZE,'sha256':EXPECTED,'transferred_bytes':manifest['transferred_bytes']}),flush=True)


if __name__=='__main__': main()
