"""Small read-only LRCLIB availability probe on exposed pilot artists only.

Raw results are candidates, not training authorization or recording matches.
No test identities, audio or private user data are sent. No publish endpoint.
"""
import argparse
import json
from pathlib import Path
from time import time,sleep
from urllib.parse import urlencode
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from data import HERE,atomic_json,sha256,rank
from inventory_muljam import normalized


def run(args):
    args.output.mkdir(parents=True,exist_ok=False)
    plan=json.loads((args.cohort/'selection.json').read_text(encoding='utf-8'))
    preferred={'mj776','mj356765','mj1031839'}
    songs=sorted(plan['songs'],key=lambda row:(row['id'] not in preferred,rank(row['id'])))[:args.songs]
    report={'schema':1,'mode':'read-only public metadata query; returned lyrics are unverified candidates',
            'selection_sha256':sha256(args.cohort/'selection.json'),'source_sha256':sha256(__file__),
            'training_use_terms_verified':False,'queries':[]}
    for song in songs:
        if time()>=args.deadline: raise TimeoutError('Work-period deadline')
        url='https://lrclib.net/api/search?'+urlencode({'artist_name':song['artist'],'track_name':song['title']})
        request=Request(url,headers={'User-Agent':'Spotifixer/local-research-pilot','Accept':'application/json'})
        try:
            with urlopen(request,timeout=20) as response:
                raw=response.read(512*1024+1)
            if len(raw)>512*1024: raise ValueError('Oversized lyrics metadata')
            values=json.loads(raw)
            if not isinstance(values,list): raise ValueError('Unexpected API shape')
            raw_path=args.output/(song['id']+'.json');raw_path.write_bytes(raw)
            exact=[row for row in values if normalized(row.get('artistName',''))==normalized(song['artist'])
                   and normalized(row.get('trackName',''))==normalized(song['title'])
                   and isinstance(row.get('duration'),(int,float)) and abs(row['duration']-song['duration'])<=2]
            row={'id':song['id'],'url':url,'returned_records':len(values),'exact_artist_title_duration_candidates':len(exact),
                 'exact_synced_candidates':sum(bool(row.get('syncedLyrics')) for row in exact),
                 'exact_word_sync_candidates':sum(bool(row.get('hasWordSync')) for row in exact),
                 'raw_sha256':sha256(raw_path),'status':'queried'}
        except HTTPError as error:
            row={'id':song['id'],'status':f'http_{error.code}','url':url}
            if error.code in (429,503):
                report['queries'].append(row);report['status']='rate_limited_checkpoint';break
        except Exception as error:
            row={'id':song['id'],'status':'query_failed','error':f'{type(error).__name__}: {error}','url':url}
        report['queries'].append(row);atomic_json(args.output/'probe.json',report);print(json.dumps(row),flush=True)
        sleep(.5)
    report.setdefault('status','complete')
    report['songs_with_exact_synced_candidate']=sum(row.get('exact_synced_candidates',0)>0 for row in report['queries'])
    atomic_json(args.output/'probe.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cohort',type=Path,default=HERE/'results/pilot-v1')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--songs',type=int,default=12)
    p.add_argument('--deadline',type=float,required=True)
    args=p.parse_args()
    if not 1<=args.songs<=20: p.error('This is a small availability probe, 1–20 songs')
    run(args)
