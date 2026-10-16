"""Prepare twelve listening checks; never infer verdicts or exact word times."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from data import HERE,atomic_json,sha256


def build(cohort):
    state=json.loads((cohort/'manifest.json').read_text())
    if state['status']!='complete':raise ValueError('Source sample incomplete')
    if (cohort/'review.json').exists():raise FileExistsError('Preserve review fixtures; use a fresh cohort for changed checks')
    songs=[]
    for row in state['songs']:
        directory=cohort/row['directory'];labels=json.loads((directory/'sections.json').read_text())
        usable=[s for s in labels if s['clean_ctc_candidate'] and len(s['text'].split())>=3]
        gaps=[s for s in labels if s['vocals']=='d' and s['end']-s['start']>=3]
        if len(usable)<2:raise ValueError('Too few usable words for two distinct listening checks')
        first=usable[len(usable)//3];second=gaps[len(gaps)//2] if gaps else usable[-1]
        if first['index']==second['index']:raise ValueError('Duplicate listening sections')
        checks=[{'section_index':s['index'],'start':s['start'],'end':s['end'],'text':s['text'],
                 'text_sha256':hashlib.sha256(s['text'].encode()).hexdigest(),'vocals':s['vocals']} for s in (first,second)]
        songs.append({'id':row['id'],'title':row['title'],'split':row['split'],'duration':row['duration_seconds'],
                      'audio':row['directory']+'/audio.wav','vocals':row['directory']+'/original-vocals.wav',
                      'wav_sha256':row['hashes']['audio.wav'],'sections_sha256':row['hashes']['sections.json'],'checks':checks})
    atomic_json(cohort/'review.json',{'schema':1,'manifest_sha256':sha256(cohort/'manifest.json'),
                                  'builder_sha256':sha256(__file__),'songs':songs})
    shutil.copyfile(HERE/'musdb-review.html',cohort/'index.html')
    print(json.dumps({'songs':len(songs),'checks':len(songs)*2,'manifest_sha256':sha256(cohort/'manifest.json')}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--cohort',type=Path,required=True)
    build(parser.parse_args().cohort)
