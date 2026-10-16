"""Acquire three explicitly linked community charts and their source recordings.

No ASR, alignment teacher or learned offset correction generates these labels.
Exact conversion is inspectable; listening must still validate chart/source fit.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import time
import wave
import zipfile
from data import HERE,ROOT,atomic_json,sha256
from ultrastar import parse,snippets
sys.path.insert(0,str(ROOT))
from local_sync.resources import ffmpeg

PIN='528f05b60cc8d6bc84b818adf7b6890db713ef68'
ARCHIVE=HERE/'results/human-source-inventory-v1/derco0n-text-archive.zip'
CHARTS=['Bloodbound - Moria','Brothers of Metal - Yggdrasil','Powerwolf - Demons are a girls best friend']


def public_audio(context):
    """Choose an ordinary audio-only file whose extractor explicitly reports no DRM."""
    candidates=[f for f in context['formats'] if f.get('has_drm') is False
                and f.get('vcodec')=='none' and f.get('acodec') not in (None,'none')
                and f.get('protocol')=='https'
                and (f.get('filesize') or f.get('filesize_approx') or 0)<=32*1024**2]
    if not candidates: raise ValueError('No supported public non-DRM audio-only format')
    yield max(candidates,key=lambda f:f.get('abr') or f.get('tbr') or 0)


def build(args):
    import yt_dlp
    from yt_dlp.version import __version__
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    if time()>=args.deadline or shutil.disk_usage(output).free<5*1024**3:
        raise TimeoutError('Deadline/free-space guard')
    path=output/'manifest.json'
    state=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {
        'schema':1,'source_archive_sha256':sha256(ARCHIVE),'builder_sha256':sha256(__file__),
        'converter_sha256':sha256(HERE/'ultrastar.py'),'yt_dlp':__version__,'status':'running','songs':{}}
    if (state['source_archive_sha256']!=sha256(ARCHIVE) or state['builder_sha256']!=sha256(__file__)
            or state['converter_sha256']!=sha256(HERE/'ultrastar.py')):
        raise ValueError('Changed source/converter: preserve output and use a fresh attempt')
    with zipfile.ZipFile(ARCHIVE) as zipped:
        for index,name in enumerate(CHARTS,1):
            identity=f'human{index:02}'
            if identity in state['songs'] and state['songs'][identity].get('status')=='complete':
                previous=state['songs'][identity]
                if sha256(output/previous['audio'].lstrip('/'))!=previous['wav_sha256']:
                    raise ValueError('Completed review audio changed')
                continue
            chart_path=next(n for n in zipped.namelist() if n.endswith('/'+name+'/'+name+'.txt'))
            prefix=chart_path.rsplit('/',1)[0]
            raw=zipped.read(chart_path);chart=parse(raw.decode('utf-8-sig'))
            if chart['headers'].get('LANGUAGE','').lower()!='english': raise ValueError('Not explicitly English')
            info=zipped.read(prefix+'/odd/info.txt').decode('utf-8-sig')
            match=re.search(r'https://www.youtube.com/watch\?v=([A-Za-z0-9_-]{11})',info)
            if not match: raise ValueError('No exact source recording link')
            video_id=match[1];url=match[0]
            directory=output/'audio'/identity;directory.mkdir(parents=True,exist_ok=True)
            attempts=len(list(directory.glob('attempt-*')))+1
            attempt=directory/f'attempt-{attempts}';attempt.mkdir()
            (attempt/'chart.txt').write_bytes(raw)
            atomic_json(attempt/'converted.json',chart)
            def guard(progress):
                if time()>=args.deadline or shutil.disk_usage(output).free<5*1024**3:
                    raise TimeoutError('Acquisition work budget/headroom')
            options={'format':public_audio,'js_runtimes':{'node':{'path':shutil.which('node')}},
                'outtmpl':str(attempt/'source.%(ext)s'),'noplaylist':True,'quiet':True,
                'socket_timeout':15,'retries':1,'extractor_retries':1,'fragment_retries':1,
                'max_filesize':32*1024**2,'overwrites':False,'continuedl':False,'progress_hooks':[guard]}
            try:
                with yt_dlp.YoutubeDL(options) as downloader:
                    metadata=downloader.extract_info(url,download=True)
                    if metadata['id']!=video_id or metadata.get('has_drm'):
                        raise ValueError('Source identity/format mismatch')
                    source=Path(downloader.prepare_filename(metadata))
                destination=attempt/'audio.wav'
                subprocess.run([ffmpeg(),'-hide_banner','-loglevel','error','-i',str(source),
                                '-ar','16000','-ac','1','-c:a','pcm_s16le',str(destination)],check=True,timeout=120)
                with wave.open(str(destination)) as handle: duration=handle.getnframes()/16000
                if chart['notes'][-1]['end']>duration+.05: raise ValueError('Chart extends beyond exact source recording')
                source_path=chart_path.split('/',1)[1]
                row={'id':identity,'status':'complete','artist':chart['headers']['ARTIST'],'title':chart['headers']['TITLE'],
                     'edition':chart['headers'].get('EDITION','unspecified'),'creator':chart['headers'].get('CREATOR','unspecified'),
                     'source_url':url,'source_video_id':video_id,'video_title':metadata.get('title'),
                     'chart_url':f'https://github.com/derco0n/UltrastarSongs/blob/{PIN}/'+source_path,
                     'chart_sha256':sha256(attempt/'chart.txt'),'converted_sha256':sha256(attempt/'converted.json'),
                     'media_sha256':sha256(source),'wav_sha256':sha256(destination),'duration':duration,
                     'audio':'/'+destination.relative_to(output).as_posix(),
                     'snippets':snippets(chart),'supplied_first_note_start':chart['notes'][0]['start'],
                     'provenance':'community karaoke chart credited to creator; recording URL supplied in same repository; manual provenance/accuracy still under review',
                     'conversion':chart['conversion'],'automatic_alignment_applied':False}
                state['songs'][identity]=row;atomic_json(path,state)
                print(json.dumps({'prepared':identity,'artist':row['artist'],'title':row['title'],'duration':duration,
                                  'first_note':row['supplied_first_note_start'],'excerpts':len(row['snippets'])}),flush=True)
            except Exception as error:
                state['songs'][identity]={'status':'failed','attempt':attempt.relative_to(output).as_posix(),
                                         'error':f'{type(error).__name__}: {error}'}
                atomic_json(path,state);raise
    state['status']='complete';atomic_json(path,state)
    atomic_json(output/'human.json',{'schema':1,'manifest_sha256':sha256(path),'kind':'community_human_chart_candidate_review',
                'songs':list(state['songs'].values())})
    shutil.copyfile(HERE/'human-review.html',output/'quick.html')
    shutil.copyfile(HERE/'human-review.html',output/'index.html')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=HERE/'results/human-review-v1')
    p.add_argument('--deadline',type=float,required=True)
    args=p.parse_args();build(args)
