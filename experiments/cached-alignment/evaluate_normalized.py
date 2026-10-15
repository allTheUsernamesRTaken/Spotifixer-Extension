"""Versioned cached-playback evaluation with exact upstream text normalization.

Every selected recording/line stays in the denominator. Unsupported or failed
conversion yields plain lyrics (zero coverage), matching the local helper.
No original exporter, metric file or alignment output is overwritten.
"""
import argparse
import json
import math
from pathlib import Path
import shutil
import statistics
import sys
import wave
from prepare_nus import ROOT,HERE,atomic_json,sha256
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(HERE.parent/"online-ctc"))
from local_sync.convert import convert_ctm
from timeline import score
from evaluate import validate_reference_text


def evaluate(directory):
    run = json.loads((directory/"run.json").read_text())
    if run["status"]!="complete" or sha256(directory/"ctm")!=run["ctm_sha256"]:
        raise ValueError("Incomplete or corrupt CTM")
    destination = directory/"normalized-v2"
    if destination.exists():
        raise ValueError("Versioned result already exists; preserve it")
    destination.mkdir()
    (destination/"source").mkdir()
    for source in [Path(__file__),ROOT/"local_sync/convert.py",HERE.parent/"online-ctc/timeline.py"]:
        shutil.copyfile(source,destination/"source"/source.name)
    jobs = json.loads((directory/"config.json").read_text())["jobs"]
    all_rows = [line.split() for line in (directory/"ctm").read_text().splitlines()]
    reports = []
    for job in jobs:
        lines = [x.strip() for x in (ROOT/job["lyrics"]).read_text(encoding="utf-8-sig").splitlines() if x.strip()]
        model_lines = [x.strip() for x in (directory/"inputs"/job["id"]/"lyrics.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
        with wave.open(str(ROOT/job["audio"]),"rb") as handle:
            duration = handle.getnframes()/handle.getframerate()
        rows = [{"word":row[4],"start":float(row[2]),"end":float(row[2])+float(row[3])} for row in all_rows if row[0]==job["id"]]
        error = None
        try:
            alignment = convert_ctm(lines,rows,duration,model_lines=model_lines)
        except ValueError as exc:
            error = str(exc)
            alignment = {"segments":[{"text":line,"start":None,"end":None,"enabled":False} for line in lines],
                         "normalizations":[],"unknown_words":[],"unsupported_lines":len(lines)}
        out = destination/job["id"]
        atomic_json(out/"alignment.json",alignment)
        segments = alignment["segments"]
        # Reference annotations enter only now, after complete predictions exist.
        reference = json.loads((ROOT/job["reference"]).read_text())
        validate_reference_text(reference,lines)
        supported = [s for s in segments if s["enabled"]]
        boundaries = sorted({0.,duration,*[min(duration,s[k]) for s in supported for k in ["start","end"]]})
        projection = []
        for t in boundaries:
            active = [i for i,s in enumerate(segments) if s["enabled"] and s["start"]<=t<s["end"]]
            projection.append({"model_time":t,"source_prefix_end":t,"compute_available_at":t,"visible_at":t,
                               "line_index":active[-1] if active else None})
        report = score(projection,reference,duration,0)
        errors = [abs(s["start"]-r["start"]) for s,r in zip(segments,reference) if s["enabled"]]
        report.update(id=job["id"],title=job["title"],mode="cached second-listen projection on ideal local clock; not first-listen",
                      conversion_error=error,unsupported_lines=alignment["unsupported_lines"],
                      normalization_count=len(alignment["normalizations"]),unknown_word_count=len(alignment["unknown_words"]),
                      fraction_line_starts_within_250ms=sum(e<=.25 for e in errors)/len(reference),
                      median_line_start_error_timed_only=statistics.median(errors) if errors else None,
                      p95_line_start_error_timed_only=sorted(errors)[math.ceil(.95*len(errors))-1] if errors else None,
                      reference_sha256=sha256(ROOT/job["reference"]),alignment_sha256=sha256(out/"alignment.json"))
        atomic_json(out/"evaluation.json",report)
        reports.append(report)
    sung = sum(x["sung_seconds"] for x in reports)
    predicted = sum(x["predicted_sung_seconds"] for x in reports)
    correct = sum(x["correct_seconds"] for x in reports)
    result = {"mode":"offline completed-recording alignment; ideal cached replay; not live browser or first-listen",
              "songs":reports,"correct_line_coverage":correct/sung,"accuracy_when_predicting":correct/predicted if predicted else None,
              "sung_abstention_rate":1-predicted/sung,"sung_seconds":sung,"correct_seconds":correct,
              "line_count":sum(x["line_count"] for x in reports),"unacquired_lines":sum(x["unacquired_lines"] for x in reports),
              "conversion_failures":sum(x["conversion_error"] is not None for x in reports),
              "unsupported_lines":sum(x["unsupported_lines"] for x in reports),"batch_pipeline_seconds":run["pipeline_seconds"],
              "source_hashes":{f.name:sha256(f) for f in (destination/"source").iterdir()},"ctm_sha256":run["ctm_sha256"]}
    atomic_json(destination/"evaluation.json",result)
    print(json.dumps({k:v for k,v in result.items() if k not in ["songs","source_hashes"]}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory",type=Path,required=True)
    a = p.parse_args()
    evaluate(a.directory)
