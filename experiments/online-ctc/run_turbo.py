"""Bounded causal Turbo replay, unfiltered words, unchanged lexical tracker.

This isolates acoustic model/filtering from the completed Whisper baseline.
No reference argument, future PCM, hosted API or timestamp prompt is accepted.
"""
import argparse
from datetime import datetime,timezone
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
from types import SimpleNamespace
import numpy as np
from acoustic import HERE
from recovery import atomic_json,append_event,sha256,process_lock,utc_now
from engine import packets,audio_info,ReceivedWindow,PositionTracker


def run(args):
    import torch
    lib = str(Path(torch.__file__).parent/"lib")
    dll = os.add_dll_directory(lib) if os.name=="nt" else None
    os.environ["PATH"] = lib+os.pathsep+os.environ["PATH"]
    from faster_whisper import WhisperModel
    torch.set_num_threads(4)
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"source").mkdir()
    shutil.copyfile(Path(__file__),args.output/"source/run_turbo.py")
    shutil.copyfile(HERE.parent/"streaming-alignment/engine.py",args.output/"source/engine.py")
    info = audio_info(args.audio)
    lines = [x.strip() for x in args.lyrics.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
    tracker = PositionTracker(lines,SimpleNamespace(max_word_age_seconds=3.,minimum_matches=2,minimum_support=.5))
    meta = {"status":"running","pid":os.getpid(),"started_at":utc_now(),"audio_info":info,
            "lyrics":str(args.lyrics.resolve()),"audio_sha256":sha256(args.audio),"lyrics_sha256":sha256(args.lyrics),
            "model":"local Whisper large-v3-turbo / CTranslate2 float16","window_seconds":10,"stride_seconds":1,
            "filters":"no segment no-speech/logprob/compression rejection; no lyric prompt",
            "faster_whisper":importlib.metadata.version("faster-whisper"),"ctranslate2":importlib.metadata.version("ctranslate2"),
            "source_sha256":sha256(Path(__file__)),"model_inventory_sha256":sha256(HERE/"turbo_inventory.json"),
            "timing":"preloaded/warmed model; causal one-second packets; FIFO availability including measured service/backlog",
            "deadline_epoch":args.deadline}
    atomic_json(args.output/"run.json",meta)
    tick = perf_counter()
    model = WhisperModel(str(HERE/".models/whisper-turbo"),device="cuda",compute_type="float16",cpu_threads=4,num_workers=1,local_files_only=True)
    list(model.transcribe(np.zeros(16000,dtype=np.float32),language="en",beam_size=1)[0])
    torch.cuda.synchronize()
    meta["load_warmup_seconds"] = perf_counter()-tick
    buffer = ReceivedWindow(10)
    previous,sequence = 0.,0
    source = iter(packets(args.audio))
    start = perf_counter()
    try:
        while True:
            tick = perf_counter()
            try: endpoint,pcm = next(source)
            except StopIteration: break
            if datetime.now(timezone.utc).timestamp() >= args.deadline:
                raise TimeoutError("Work-period deadline reached")
            buffer.accept(endpoint,pcm)
            left,audio = buffer.snapshot()
            preprocess = perf_counter()-tick
            torch.cuda.synchronize(); tick = perf_counter()
            segments,_ = model.transcribe(audio,language="en",beam_size=1,temperature=0,word_timestamps=True,
                            condition_on_previous_text=False,no_speech_threshold=None,log_prob_threshold=None,compression_ratio_threshold=None)
            segments = list(segments)
            words = [{"text":word.word,"start":left+word.start,"end":left+word.end}
                     for segment in segments for word in segment.words or []]
            prediction = tracker.select(words,endpoint)
            torch.cuda.synchronize(); inference = perf_counter()-tick
            service = preprocess+inference
            if service>120: raise TimeoutError("Invalid suspended-host timing: service exceeded 120 s")
            beginning = max(endpoint,previous); previous = beginning+service
            append_event(args.output/"events.jsonl",{"sequence":sequence,"prefix_end":endpoint,"window_start":max(0.,left),"window_end":endpoint,
                         "inference_start":beginning,"inference_seconds":inference,"service_seconds":service,"preprocess_seconds":preprocess,
                         "queue_seconds":beginning-endpoint,"available_at":previous,"words":words,"transcript":' '.join(s.text for s in segments),**prediction})
            sequence += 1
            if sequence%20==0: atomic_json(args.output/"progress.json",{"sequence":sequence,"prefix_end":endpoint})
    except Exception as error:
        meta.update(status="failed",error=f"{type(error).__name__}: {error}")
        raise
    else: meta["status"]="complete"
    finally:
        meta.update(finished_at=utc_now(),events=sequence,processing_wall_seconds=perf_counter()-start)
        if (args.output/"events.jsonl").exists(): meta["events_sha256"] = sha256(args.output/"events.jsonl")
        atomic_json(args.output/"run.json",meta)
    print(json.dumps({k:meta[k] for k in ["status","events","processing_wall_seconds"]}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audio",type=Path,required=True); p.add_argument("--lyrics",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True); p.add_argument("--deadline",type=float,required=True)
    a=p.parse_args()
    with process_lock(HERE.parent/"streaming-alignment/results/gpu.lock"): run(a)
