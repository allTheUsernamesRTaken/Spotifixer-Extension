"""Unprompted offline transcription of audit excerpts, for error triage only.

No transcript is a manual annotation. Full available clip context is permitted
because this generates training-data diagnostics, never first-listen predictions.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
from time import time,perf_counter
import wave
import numpy as np
import torch
from data import HERE,ROOT,atomic_json,sha256
from recovery import process_lock


def run(args):
    args.output.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(__file__,args.output/'source.py')
    library=str(Path(torch.__file__).parent/'lib')
    dll=os.add_dll_directory(library) if os.name=='nt' else None
    os.environ['PATH']=library+os.pathsep+os.environ['PATH']
    from faster_whisper import WhisperModel
    torch.set_num_threads(4)
    model=WhisperModel(str(HERE.parent/'online-ctc/.models/whisper-turbo'),device='cuda',compute_type='float16',cpu_threads=4,num_workers=1,local_files_only=True)
    audit=json.loads(args.audit.read_text(encoding='utf-8'))
    output={'schema':1,'role':'OFFLINE_MODEL_TRANSCRIPT_TRIAGE_ONLY','manual_listening':False,
            'selection_sha256':audit['selection_sha256'],'source_sha256':sha256(__file__),
            'model_inventory_sha256':sha256(HERE.parent/'online-ctc/turbo_inventory.json'),'clips':[]}
    for song in [audit['songs'][0],audit['songs'][1],audit['songs'][3]]:
        candidates=[line for line in song['lines'] if line['start']>=3 and line['end']-line['start']<=10 and len(line['text'].split())>=3]
        line=next((line for line in candidates if line['flags']),candidates[0] if candidates else song['lines'][0])
        if time()>=args.deadline: raise TimeoutError('Work-period deadline')
        left=max(0,line['start']-2);right=min(song['duration'],line['end']+2)
        audio=args.audit.parent/song['audio'].lstrip('/')
        if sha256(audio)!=song['wav_sha256']: raise ValueError('Audit audio changed')
        with wave.open(str(audio)) as handle:
            handle.setpos(round(left*16000))
            pcm=np.frombuffer(handle.readframes(round((right-left)*16000)),dtype='<i2').astype(np.float32)/32768
        tick=perf_counter()
        segments,_=model.transcribe(pcm,language='en',beam_size=5,temperature=0,word_timestamps=True,
                                    condition_on_previous_text=False,no_speech_threshold=.6)
        segments=list(segments)
        clip={'id':song['id'],'line':line['index'],'proposed_text':line['text'],
              'proposed_start':line['start'],'proposed_end':line['end'],'clip_start':left,'clip_end':right,
              'transcript':' '.join(segment.text.strip() for segment in segments),
              'words':[{'text':word.word,'start':left+word.start,'end':left+word.end,'probability':word.probability}
                       for segment in segments for word in segment.words or []],
              'service_seconds':perf_counter()-tick}
        output['clips'].append(clip);atomic_json(args.output/'triage.json',output)
        print(json.dumps({key:clip[key] for key in ('id','line','proposed_text','transcript','service_seconds')}),flush=True)
    output['status']='complete';atomic_json(args.output/'triage.json',output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',type=Path,default=HERE/'results/audit-v1/audit.json')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--deadline',type=float,required=True)
    args=parser.parse_args()
    with process_lock(ROOT/'experiments/streaming-alignment/results/gpu.lock'):
        run(args)
