"""Human no-singing training mixtures as local acoustic negatives/backgrounds.

Only MUSDB training songs and author d sections. Keep300ms boundary margins and
require co-packaged studio vocals below the conservative energy threshold across
the entire crop. Energy is a weak additional rejection check, not teacher words.
No development/test music or learned source separator enters preparation.
"""
import argparse
import json
from pathlib import Path
import shutil
from time import time,sleep
import wave
import numpy as np
from data import HERE,atomic_json,sha256
from musdb_corpus import MusdbCorpus
from model import STRIDE,RECEPTIVE


def prepare(args):
    if time()>=args.deadline:raise TimeoutError('Work-period deadline')
    corpus=MusdbCorpus(args.corpus,args.review);args.output.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(__file__,args.output/'prepare-source.py')
    result={'schema':1,'status':'running','source_manifest_sha256':sha256(args.corpus/'manifest.json'),
        'source_review_sha256':sha256(args.review),'prepare_sha256':sha256(__file__),
        'split':args.split,'meaning':'Human author d no-singing sections,300ms margins,studio-vocal energy rejection; whole4s background crops',
        'limits':'Original vocals can contain breaths/bleed. Low stem energy is an additional weak screen; not human framewise certification.',
        'test_backgrounds':False,'clips':[],'rejected':0}
    cache=json.loads((args.cache/'manifest.json').read_text()) if args.cache else None
    if cache and (cache['source_manifest_sha256']!=result['source_manifest_sha256'] or args.split!=cache.get('split','train')):
        raise ValueError('Cache source or split differs')
    def checkpoint():
        # Windows readers/OneDrive can briefly deny replacement of this one
        # file. Retry the same atomic write; never delete the preserved receipt.
        for attempt in range(6):
            try:atomic_json(args.output/'manifest.json',result);return
            except PermissionError:
                if attempt==5:raise
                sleep(.05*2**attempt)
    for record in corpus.records[args.split]:
        if record['vocals']!='d':continue
        if time()>=args.deadline:result['status']='deadline_checkpoint';break
        song=corpus.songs[record['id']];section=song['labels'][record['line']]
        first=int(np.ceil((section['start']+.3)*16000/STRIDE))*STRIDE
        last=int(np.floor((section['end']-.3)*16000))
        duration=64000
        if last-first<duration:continue
        rms,_,low=corpus.activity_proxy(record['id'])
        for left in range(first,last-duration+1,duration):
            right=left+duration;indices=np.arange((duration-RECEPTIVE)//STRIDE+1)+left//STRIDE
            if np.any(rms[indices]>=low):result['rejected']+=1;continue
            pcm=corpus.audio(record['id'])[left:right]
            if len(pcm)!=duration or np.sqrt(np.mean(pcm.astype(np.float64)**2))<.003:
                result['rejected']+=1;continue
            name=f"{record['id']}-{record['line']}-{left}.wav"
            cached=next((r for r in cache['clips'] if r['id']==name),None) if cache else None
            if cached:
                origin=args.cache/name
                if sha256(origin)!=cached['sha256']:raise ValueError('Cached background changed')
                shutil.copyfile(origin,args.output/name)
            else:
                with wave.open(str(args.output/name),'wb') as handle:
                    handle.setnchannels(1);handle.setsampwidth(2);handle.setframerate(16000)
                    handle.writeframes(np.rint(pcm*32768).astype('<i2').tobytes())
            result['clips'].append({'id':name,'song_id':record['id'],'artist':song['row']['artist_key'],'section':record['line'],
                'source_mixture_sha256':song['row']['hashes']['audio.wav'],'source_sections_sha256':song['row']['hashes']['sections.json'],
                'left_sample':left,'right_sample':right,'source_section_start':section['start'],'source_section_end':section['end'],
                'max_original_vocal_frame_rms':float(rms[indices].max()),'vocal_rejection_threshold':float(low),
                'mixture_rms':float(np.sqrt(np.mean(pcm.astype(np.float64)**2))),'sha256':sha256(args.output/name)})
        checkpoint()
    if result['status']=='running':result['status']='complete'
    checkpoint()
    print(json.dumps({'status':result['status'],'clips':len(result['clips']),'songs':len({r['song_id'] for r in result['clips']}),'rejected':result['rejected']}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('corpus','review','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--split',choices=['train','valid'],default='train');parser.add_argument('--cache',type=Path)
    parser.add_argument('--deadline',type=float,required=True);prepare(parser.parse_args())
