"""Adapter to the already-installed local NUS/WSL aligner, no network calls."""
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
import time
import re
from .core import ROOT,atomic,alignment_output
from .convert import convert_ctm


def restore_lines(segments,lines):
    # stable-ts reconstructs segment text by concatenating word strings; its
    # legacy exporter supplies no leading spaces. Word identity was checked by
    # convert_autolyrix.py. Restore display text only after an exact normalized
    # line/order check; a different transcription still fails closed.
    normalize = lambda text: re.sub(r"\W+","",text.casefold())
    if len(segments) != len(lines) or any(normalize(s["text"]) != normalize(line) for s,line in zip(segments,lines)):
        raise ValueError("Aligner changed the lyric line sequence")
    return [{"text":line,"start":s["start"],"end":s["end"]} for s,line in zip(segments,lines)]


def align(session,deadline=None):
    period_end = min(deadline or time.time()+1800,time.time()+1800)
    if period_end-time.time() < 120:
        raise TimeoutError("Insufficient time before the work-period deadline")
    python = ROOT / "experiments/lyrics-alignment/.venv/Scripts/python.exe"
    output = alignment_output(session.directory)
    config = session.directory/(output.name+'-config.json')
    atomic(config,{"jobs":[{"id":"capture","audio":(getattr(session,'model_audio',None) or session.directory/"audio.wav").relative_to(ROOT).as_posix(),
                           "lyrics":(session.directory/"lyrics.txt").relative_to(ROOT).as_posix()}]})
    with (session.directory/(output.name+'-aligner.log')).open("x",encoding="utf-8") as log:
        subprocess.run([str(python),str(ROOT/"experiments/cached-alignment/prepare_nus.py"),
                        "--config",str(config),"--output",str(output),"--deadline",str(period_end)],
                       check=True,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
        rows = [row.split() for row in (output/"ctm").read_text().splitlines()]
        rows = [{"start":float(row[2]),"end":float(row[2])+float(row[3]),"word":row[4]} for row in rows]
        model_lines = [x.strip() for x in (output/"inputs/capture/lyrics.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
        result = convert_ctm(session.lines,rows,(session.alignment_samples or session.samples)/16000,model_lines=model_lines)
        atomic(output/"alignment.json",result)
    return result["segments"]
