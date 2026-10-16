"""Bounded offline teacher labels for the fixed cohort, never human references."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import time,perf_counter
from prepare_muljam import HERE,ROOT,atomic_json,sha256
from fit_transitions import linux
sys.path.insert(0,str(ROOT))
from local_sync.fast_nus import run as align
from local_sync.convert import VOCABULARY,model_tokens
from local_sync.resources import process_lock

CAP=int(1.25*1024**3)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort',type=Path,default=HERE/'results/muljam-cohort-v1')
    parser.add_argument('--output',type=Path,default=HERE/'results/muljam-dense-teacher-v1')
    parser.add_argument('--deadline',type=float,required=True)
    args=parser.parse_args()
    output=args.output.resolve(); output.mkdir(parents=True,exist_ok=True)
    cohort=args.cohort.resolve()
    selection=json.loads((cohort/'selection.json').read_text())
    features=json.loads((cohort/'features/manifest.json').read_text())
    receipts=json.loads((cohort/'mirror/audio-receipts.json').read_text())
    if features['status']!='complete' or receipts['status']!='complete' or features['selection_sha256']!=sha256(cohort/'selection.json'):
        raise ValueError('Verified fixed features/audio required')
    path=output/'manifest.json'
    manifest=json.loads(path.read_text()) if path.exists() else {'schema':1,'status':'running','plan_commit':'d472179',
        'selection_sha256':sha256(cohort/'selection.json'),'features_manifest_sha256':sha256(cohort/'features/manifest.json'),
        'deadline_epoch':args.deadline,'batches':{},'supervision':'offline NUS model-generated transition labels only, no human references'}
    if manifest['selection_sha256']!=sha256(cohort/'selection.json') or manifest['features_manifest_sha256']!=sha256(cohort/'features/manifest.json'):
        raise ValueError('Cohort/features changed')
    vocabulary={word:int(number) for word,number in (line.rsplit(None,1) for line in VOCABULARY.read_text().splitlines())}
    symbols={value:key for key,value in vocabulary.items()}
    oov=int((VOCABULARY.parent/'oov.int').read_text())
    runtime=ROOT/'local_sync/.state/cpu-runtime-v2'
    vendor=ROOT/'experiments/lyrics-alignment/.tools/vendor/NUSAutoLyrixAlign'
    for number,first in enumerate(range(0,len(selection['songs']),8)):
        key=f'{number:02}'; songs=selection['songs'][first:first+8]
        if key in manifest['batches'] and manifest['batches'][key]['status']=='complete':
            previous=manifest['batches'][key]
            if sha256(output/previous['labels_file'])!=previous['labels_sha256']: raise ValueError('Frozen teacher labels changed')
            continue
        if time()>=args.deadline or shutil.disk_usage(output).free<3*1024**3:
            raise TimeoutError('Teacher deadline/free-space guard')
        if sum(p.stat().st_size for p in output.rglob('*') if p.is_file())>CAP:
            raise ValueError('Teacher output cap reached; preserve checkpoint before further work')
        attempts=list(output.glob(f'batch-{key}-attempt-*'))
        directory=output/f'batch-{key}-attempt-{len(attempts)+1}'
        config=output/f'{directory.name}.json'
        jobs=[]
        for song in songs:
            audio=cohort/'audio'/song['id']/'audio.wav'; lyrics=audio.with_name('lyrics.txt')
            if sha256(audio)!=receipts['songs'][song['id']]['wav_sha256'] or sha256(lyrics)!=song['lyrics_sha256']:
                raise ValueError('Teacher input changed')
            jobs.append({'id':song['id'],'audio':audio.relative_to(ROOT).as_posix(),'lyrics':lyrics.relative_to(ROOT).as_posix()})
        atomic_json(config,{'jobs':jobs})
        manifest['batches'][key]={'status':'running','directory':directory.name}
        atomic_json(path,manifest)
        started=perf_counter()
        align(config,directory,args.deadline,archive=ROOT/'local_sync/.state/lexicon-archive-v1',runtime=runtime)
        ctm=defaultdict(list)
        for line in (directory/'ctm').read_text().splitlines():
            fields=line.split()
            if len(fields)!=5 or float(fields[3])<=0: raise ValueError('Malformed/zero-duration teacher word')
            ctm[fields[0]].append(fields[4])
        unknowns={}
        for song in songs:
            tokens=[word for line in song['lyrics'].splitlines() for word in model_tokens(line)[0]]
            expected=[symbols[vocabulary.get(word,oov)] for word in tokens]
            if ctm[song['id']]!=expected: raise ValueError('Teacher CTM changed supplied lyric sequence')
            unknowns[song['id']]=[word for word in tokens if word not in vocabulary]
        labels_path=directory/'dense-labels.json'
        command=['wsl','-d','Ubuntu-24.04','--','timeout','120','singularity','exec','--bind','/mnt/c:/mnt/c',linux(vendor/'kaldi.simg'),
                 linux(HERE/'.build/export-dense-labels-v1'),linux(runtime/'exp_asru_PHON/chain/cnn-tdnn_sp/final.mdl'),
                 linux(VOCABULARY.with_name('phones.txt')),'ark:'+linux(directory/'ali.ark'),linux(labels_path)]
        with (directory/'labels.log').open('w') as log: subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
        labels=json.loads(labels_path.read_text())
        if labels['classes']!=['BACKGROUND']+selection['classes'][1:] or set(labels['labels'])!={song['id'] for song in songs}:
            raise ValueError('Teacher class/identity mismatch')
        for song in songs:
            values=labels['labels'][song['id']]
            if len(values)!=features['songs'][song['id']]['frames'] or any(not -1<=value<40 for value in values):
                raise ValueError('Teacher/training feature grid or class mismatch')
        manifest['batches'][key].update(status='complete',labels_file=labels_path.relative_to(output).as_posix(),labels_sha256=sha256(labels_path),
            teacher_run_sha256=sha256(directory/'run.json'),unknown_words=unknowns,frames=labels['frames'],ignored_spn_frames=labels['ignored_spn_frames'],
            wall_seconds=perf_counter()-started,source_sha256=sha256(__file__),label_binary_sha256=sha256(HERE/'.build/export-dense-labels-v1'))
        atomic_json(path,manifest)
        size=sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
        print(json.dumps({'teacher_batch':key,'songs_complete':min(first+8,len(selection['songs'])),'seconds':perf_counter()-started,'teacher_bytes':size}),flush=True)
        if size>CAP: raise ValueError('Teacher output cap reached; preserve all outputs')
    manifest.update(status='complete',frames=sum(row['frames'] for row in manifest['batches'].values()),
                    ignored_spn_frames=sum(row['ignored_spn_frames'] for row in manifest['batches'].values()))
    atomic_json(path,manifest)
    print(json.dumps({'status':'complete','frames':manifest['frames'],'ignored_spn_frames':manifest['ignored_spn_frames']}),flush=True)


if __name__=='__main__':
    with process_lock(ROOT/'experiments/cached-alignment/results/legacy.lock'): main()
