"""Prepare the two remaining English artist groups without result-based selection."""
import json
from pathlib import Path
import subprocess
import sys
import urllib.parse
from prepare_nus import ROOT,HERE,atomic_json,sha256,utc_now
sys.path.insert(0,str(HERE.parent/'streaming-alignment'))
from prepare_evaluation import get_bytes,DEVELOPMENT
from align import configure_ffmpeg


def prepare():
    metadata = HERE.parent/'streaming-alignment/input/evaluation/metadata.jsonl'
    old = json.loads((HERE.parent/'streaming-alignment/configs/evaluation-selection.json').read_text())
    fresh = json.loads((HERE/'configs/fresh-selection.json').read_text())
    if sha256(metadata) != old['metadata_sha256'] or old['revision'] != fresh['revision']:
        raise ValueError('Pinned dataset changed')
    rows = [json.loads(s) for s in metadata.read_text().splitlines()]
    excluded = DEVELOPMENT | {s['name'] for selection in [old,fresh] for s in selection['songs']}
    artists = {r['artist'].casefold() for r in rows if r['name'] in excluded}
    selected = [r for r in sorted(rows,key=lambda r:r['name']) if r['language']=='en'
                and r['artist'].casefold() not in artists]
    if len(selected)!=2 or len({r['artist'].casefold() for r in selected})!=2:
        raise ValueError('Expected exactly two remaining artists')
    selection_path = HERE/'configs/remaining-selection.json'
    base = f"https://huggingface.co/datasets/jamendolyrics/jamendolyrics/resolve/{old['revision']}/subsets/en/"
    if not selection_path.exists():
        atomic_json(selection_path,{'selected_at':utc_now(),'revision':old['revision'],
            'metadata_sha256':sha256(metadata),'selection_rule':'All remaining English artists after excluding the sixteen prior artists and both development artists',
            'pretraining_overlap':'unknown','songs':[{'id':f'new{i:02d}','name':r['name'],'artist':r['artist'],
                'title':r['title'],'license':r['license_type'],'source':r['url']} for i,r in enumerate(selected,1)]})
    selection = json.loads(selection_path.read_text())
    if [s['name'] for s in selection['songs']] != [r['name'] for r in selected]:
        raise ValueError('Frozen selection differs')
    inference, evaluation, receipts = {'jobs':[]}, {'jobs':[]}, []
    downloaded = 0
    for song,row in zip(selection['songs'],selected):
        directory = HERE/'input/remaining'/song['id']; directory.mkdir(parents=True,exist_ok=True)
        mp3, wav = directory/'audio.mp3', directory/'audio.wav'
        url = base+urllib.parse.quote(row['file_name'],safe='/')
        if not mp3.exists():
            data = get_bytes(url,64*1024**2)
            downloaded += len(data)
            if downloaded > 128*1024**2: raise ValueError('Bounded two-song download cap')
            temporary = mp3.with_suffix('.partial'); temporary.write_bytes(data); temporary.replace(mp3)
        if not wav.exists():
            subprocess.run([configure_ffmpeg(),'-hide_banner','-loglevel','error','-i',str(mp3),'-ar','44100','-ac','1',str(wav)],check=True)
        for path,data in [(directory/'lyrics.txt','\n'.join(line['text'] for line in row['lines'])),
                          (directory/'reference.json',json.dumps(row['lines'],indent=2))]:
            if path.exists() and path.read_text(encoding='utf-8') != data:
                raise ValueError('Existing prepared text differs')
            if not path.exists(): path.write_text(data,encoding='utf-8')
        job = {'id':song['id'],'audio':wav.relative_to(ROOT).as_posix(),
               'lyrics':(directory/'lyrics.txt').relative_to(ROOT).as_posix()}
        inference['jobs'].append(job)
        evaluation['jobs'].append({**job,'reference':(directory/'reference.json').relative_to(ROOT).as_posix()})
        receipts.append({**song,'audio_url':url,'mp3_sha256':sha256(mp3),'wav_sha256':sha256(wav),
            'lyrics_sha256':sha256(directory/'lyrics.txt'),'reference_sha256':sha256(directory/'reference.json')})
    for name,value in [('remaining-inference.json',inference),('remaining-evaluation.json',evaluation)]:
        path = HERE/'configs'/name
        if path.exists() and json.loads(path.read_text()) != value: raise ValueError('Existing config differs')
        if not path.exists(): atomic_json(path,value)
    receipt = HERE/'input/remaining/preparation.json'
    if not receipt.exists(): atomic_json(receipt,{'prepared_at':utc_now(),'songs':receipts,'downloaded_bytes':downloaded})
    print(json.dumps({'songs':len(selected),'downloaded_bytes':downloaded,'selection':str(selection_path)}))


if __name__ == '__main__': prepare()
