"""Completed-recording NUS alignment with an exact song-specific lexicon.

The learned model, supplied lyric sequence and original pronunciation paths are
unchanged. A memory-mapped index avoids materializing the 4.18 GB global L.fst.
This is offline alignment after capture, never evidence of first-listen sync.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import time
from .core import ROOT,atomic,alignment_output
from .convert import model_tokens,VOCABULARY
from .resources import ffmpeg,process_lock

HERE=Path(__file__).resolve().parent
VENDOR=VOCABULARY.parents[2]
INDEX=ROOT/'experiments/online-nus/.build/lexicon-index'
ARCHIVE=ROOT/'local_sync/.state/lexicon-archive-v1'


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def linux(path):
    value=Path(path).resolve().as_posix()
    if len(value)<3 or value[1:3]!=':/':raise ValueError('Expected a local Windows drive')
    return '/mnt/'+value[0].lower()+value[2:]


def run(config,output,deadline,index=INDEX,archive=None,acoustic_scores=False,runtime=None,ffmpeg_path=None):
    config,output,index=Path(config),Path(output),Path(index)
    output.mkdir(parents=True,exist_ok=False)
    snapshot=output/'source';snapshot.mkdir()
    for name in ['fast_nus.py','fast_nus.sh','launch_fast_nus.sh','fst_index.py','lexicon_archive.py','convert.py','core.py','acoustic_support.py','resources.py','prepare_runtime.py']:
        shutil.copyfile(HERE/name,snapshot/name)
    shutil.copyfile(config,output/'config.json')
    meta={'status':'preparing','started_at':datetime.now(timezone.utc).isoformat(),'pid':os.getpid(),
          'mode':'completed recording / offline NUS with exact '+('archived' if archive else 'indexed')+' lexicon',
          'research_acoustic_scores':acoustic_scores,
          'deadline_epoch':deadline,'source_sha256':{p.name:sha(p) for p in snapshot.iterdir()},
          'runtime_backend':'direct' if runtime else 'container'}
    atomic(output/'run.json',meta)
    began=time.perf_counter()
    try:
        vendor = Path(runtime).resolve() if runtime else VENDOR
        vocabulary = vendor/'data/lang_asru_PHON_final_mirex/words.txt'
        if runtime:
            if not archive: raise ValueError('Standalone runtime requires the prepared pronunciation archive')
            from .prepare_runtime import validate
            validate(vendor)
            shutil.copyfile(vendor/'runtime.json',output/'runtime-manifest.json')
            meta['runtime_manifest_sha256']=sha(vendor/'runtime.json')
        if acoustic_scores:
            (output/'score-acoustics.flag').touch()
        # Keep the exact existing preprocessing, with no experiment-package import.
        jobs=json.loads(config.read_text(encoding='utf-8'))['jobs']
        dictionary={word:int(number) for word,number in (s.rsplit(None,1) for s in vocabulary.read_text().splitlines())}
        oov=int((vocabulary.parent/'oov.int').read_text())
        wave_rows=[];text_rows=[];all_ids=[];receipts=[];seen=set()
        for job in sorted(jobs,key=lambda j:j['id']):
            name=job['id']
            if not name.isalnum() or name in seen:raise ValueError('Unique alphanumeric utterance IDs required')
            seen.add(name)
            directory=output/'inputs'/name;directory.mkdir(parents=True)
            audio,lyrics=ROOT/job['audio'],ROOT/job['lyrics']
            if time.time()>=deadline:raise TimeoutError('Work-period deadline')
            subprocess.run([ffmpeg(ffmpeg_path),'-hide_banner','-loglevel','error','-i',str(audio),
                            '-ar','16000','-ac','1',str(directory/'audio.wav')],check=True,
                           timeout=max(1,min(180,int(deadline-time.time()))))
            lines=[s.strip() for s in lyrics.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
            (directory/'lyrics.txt').write_text('\n'.join(lines),encoding='utf-8',newline='\n')
            words=[word for line in lines for word in model_tokens(line)[0]]
            ids=[dictionary.get(word,oov) for word in words]
            if not ids:raise ValueError('No supported lyric tokens')
            all_ids.extend(ids)
            wave_rows.append(name+' '+linux(directory/'audio.wav'))
            text_rows.append(name+' '+' '.join(map(str,ids)))
            receipts.append({'id':name,'audio_sha256':sha(audio),'lyrics_sha256':sha(lyrics),
                             'prepared_audio_sha256':sha(directory/'audio.wav'),'normalized_word_count':len(words)})
        (output/'wav.scp').write_text('\n'.join(wave_rows)+'\n',encoding='utf-8',newline='\n')
        (output/'text.int').write_text('\n'.join(text_rows)+'\n',encoding='ascii',newline='\n')
        if archive:
            from .lexicon_archive import ArchivedLexicon
            reader=ArchivedLexicon(archive)
        else:
            from .fst_index import IndexedLexicon
            reader=IndexedLexicon(VOCABULARY.with_name('L.fst'),index)
        try:meta['lexicon']=reader.extract(all_ids,output/'L.fst',deadline=deadline)
        finally:reader.close()
        meta.update(inputs=receipts,prepared_seconds=time.perf_counter()-began,
                    model_sha256=sha(vendor/'exp_asru_PHON/chain/cnn-tdnn_sp/final.mdl'))
        remaining=int(deadline-time.time())
        if remaining<30:raise TimeoutError('Insufficient time before deadline')
        command=['wsl','-d','Ubuntu-24.04','--','timeout','--signal=TERM','--kill-after=10s',str(min(remaining,1800)),
                 'bash',linux(snapshot/'launch_fast_nus.sh'),linux(vendor),linux(output),'direct' if runtime else 'container',
                 linux(ROOT/'experiments/cached-alignment/results/legacy-linux.lock')]
        meta.update(status='running',command=command)
        atomic(output/'run.json',meta)
        tick=time.perf_counter()
        with (output/'worker.log').open('w',encoding='utf-8') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=remaining+20)
        memory=re.search(r'Maximum resident set size \(kbytes\):\s*(\d+)',(output/'worker.log').read_text(encoding='utf-8'))
        if memory:meta['peak_child_rss_kib']=int(memory[1])
        meta.update(status='complete',alignment_seconds=time.perf_counter()-tick,ctm_sha256=sha(output/'ctm'))
        if acoustic_scores:
            meta['frame_acoustic_scores_sha256']=sha(output/'frame-loglikes.txt')
    except Exception as error:
        meta.update(status='failed',error=f'{type(error).__name__}: {error}')
        raise
    finally:
        if os.name=='nt':
            import ctypes
            from ctypes import wintypes
            class Counters(ctypes.Structure):
                _fields_=[('cb',wintypes.DWORD),('faults',wintypes.DWORD)]+[(name,ctypes.c_size_t) for name in
                          ['peak_working_set','working_set','peak_paged','paged','peak_nonpaged','nonpaged','pagefile','peak_pagefile']]
            counters=Counters();counters.cb=ctypes.sizeof(counters)
            ctypes.windll.kernel32.GetCurrentProcess.restype=wintypes.HANDLE
            ctypes.windll.psapi.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
            if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(),ctypes.byref(counters),counters.cb):
                meta['preparation_process_peak_working_set_bytes']=counters.peak_working_set
        meta.update(finished_at=datetime.now(timezone.utc).isoformat(),pipeline_seconds=time.perf_counter()-began)
        atomic(output/'run.json',meta)
    print(json.dumps({k:meta[k] for k in ['status','prepared_seconds','alignment_seconds','pipeline_seconds']}),flush=True)
    return meta


def align(session,deadline=None,archive=None,acoustic_outliers=False,runtime=None,ffmpeg_path=None):
    """Manager adapter: same strict display-text/word checks as the old helper."""
    from .convert import convert_ctm
    period_end=min(deadline or time.time()+1800,time.time()+1800)
    if period_end-time.time()<30:raise TimeoutError('Insufficient time before work-period deadline')
    output=alignment_output(session.directory)
    config=session.directory/(output.name+'-config.json')
    atomic(config,{'jobs':[{'id':'capture','audio':(getattr(session,'model_audio',None) or session.directory/'audio.wav').relative_to(ROOT).as_posix(),
                           'lyrics':(session.directory/'lyrics.txt').relative_to(ROOT).as_posix()}]})
    with process_lock(ROOT/'experiments/cached-alignment/results/legacy.lock'):
        run(config,output,period_end,archive=archive,acoustic_scores=acoustic_outliers,
            runtime=runtime,ffmpeg_path=ffmpeg_path)
    rows=[row.split() for row in (output/'ctm').read_text().splitlines()]
    words=[{'start':float(row[2]),'end':float(row[2])+float(row[3]),'word':row[4]} for row in rows]
    lines=[line.strip() for line in (output/'inputs/capture/lyrics.txt').read_text(encoding='utf-8').splitlines() if line.strip()]
    vocabulary = None
    if runtime:
        vocabulary={s.rsplit(None,1)[0] for s in (Path(runtime)/'data/lang_asru_PHON_final_mirex/words.txt').read_text().splitlines()}
    result=convert_ctm(session.lines,words,(session.alignment_samples or session.samples)/16000,model_lines=lines,vocabulary=vocabulary)
    if acoustic_outliers:
        from .acoustic_support import apply,read_scores,PROFILE
        tick=time.perf_counter()
        result['segments'],support=apply(result['segments'],read_scores(output/'frame-loglikes.txt')['capture'],
                                        (session.alignment_samples or session.samples)/16000)
        result['support']={**support,'postprocessing_seconds':time.perf_counter()-tick}
        session.model_profile=PROFILE
    atomic(output/'alignment.json',result)
    return result['segments']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--deadline',type=float,required=True);p.add_argument('--index',type=Path,default=INDEX)
    p.add_argument('--archive',type=Path)
    p.add_argument('--acoustic-scores',action='store_true',help='Research only: retain aligned per-frame acoustic scores')
    p.add_argument('--runtime',type=Path,help='Verified extracted CPU runtime; bypass Singularity for inference')
    p.add_argument('--ffmpeg',type=Path,help='Local FFmpeg executable')
    args=p.parse_args()
    with process_lock(ROOT/'experiments/cached-alignment/results/legacy.lock'):
        run(args.config,args.output,args.deadline,args.index,args.archive,args.acoustic_scores,args.runtime,args.ffmpeg)


if __name__=='__main__':main()
