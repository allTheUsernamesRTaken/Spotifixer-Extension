"""Convert completed CTM, then measure offline boundaries and cached playback.

No annotation boundary is used to generate timestamps or gate predictions.
This is second-listen/cached scoring; it cannot establish first-listen quality.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
from prepare_nus import ROOT,HERE,atomic_json,sha256
sys.path.insert(0,str(HERE.parent / "online-ctc"))
from timeline import score


def export(directory):
    meta = json.loads((directory / "run.json").read_text())
    if meta["status"] != "complete" or sha256(directory / "ctm") != meta["ctm_sha256"]:
        raise ValueError("Incomplete or corrupt completed alignment")
    config = json.loads((directory / "config.json").read_text())
    rows = [line.split() for line in (directory / "ctm").read_text().splitlines()]
    reports = []
    for job in config["jobs"]:
        out = directory / "songs" / job["id"]
        out.mkdir(parents=True,exist_ok=True)
        selected = [row for row in rows if row[0] == job["id"]]
        if not selected:
            raise ValueError(f"No predicted words for {job['id']}")
        (out / "words.txt").write_text("\n".join(f"{row[2]} {float(row[2])+float(row[3]):.6f} {row[4]}" for row in selected))
        atomic_json(out / "run.json", {"model":"NUS AutoLyrixAlign", "mode":"offline completed recording",
                                       "batch_pipeline_seconds":meta["pipeline_seconds"],"batch_size":len(config["jobs"])})
        subprocess.run([sys.executable,str(HERE.parent / "lyrics-alignment/convert_autolyrix.py"),
                        "--lyrics",str(ROOT / job["lyrics"]),"--output-dir",str(out)],check=True,stdout=subprocess.DEVNULL)
        segments = json.loads((out / "alignment.json").read_text())["segments"]
        reference = json.loads((ROOT / job["reference"]).read_text())
        if len(segments) != len(reference):
            raise ValueError("Missing predicted lines")
        import wave
        with wave.open(str(ROOT / job["audio"]),"rb") as stream:
            duration = stream.getnframes()/stream.getframerate()
        if any(not (math.isfinite(s["start"]) and math.isfinite(s["end"]) and 0 <= s["start"] <= s["end"] <= duration+.05) for s in segments):
            raise ValueError("Invalid predicted timestamps")
        normalize = lambda text: ''.join(c for c in text.lower() if c.isalnum())
        if any(normalize(s["text"]) != normalize(r["text"]) for s,r in zip(segments,reference)):
            raise ValueError("Lyric/reference text mismatch")
        boundaries = sorted({0.,duration,*[min(duration,s[k]) for s in segments for k in ["start","end"]]})
        # Project the already-cached intervals to an ideal local playback clock.
        # source_prefix_end=frame time here is a scoring adapter only: the cache
        # existed before replay; it is explicitly not a causal acoustic event.
        predictions = []
        for t in boundaries:
            active = [i for i,s in enumerate(segments) if s["start"] <= t < s["end"]]
            predictions.append({"source_prefix_end":t,"model_time":t,"compute_available_at":t,
                                "visible_at":t,"line_index":active[-1] if active else None})
        report = score(predictions,reference,duration,0)
        errors = [abs(s["start"]-r["start"]) for s,r in zip(segments,reference)]
        report.update(id=job["id"],title=job["title"],mode="cached second-listen playback on ideal local clock; not first-listen",
                      line_start_within_250ms=sum(e<=.25 for e in errors)/len(errors),
                      median_line_start_error=__import__('statistics').median(errors),
                      p95_line_start_error=sorted(errors)[math.ceil(.95*len(errors))-1],
                      max_line_start_error=max(errors),alignment_sha256=sha256(out / "alignment.json"),
                      reference_sha256=sha256(ROOT / job["reference"]),audio_sha256=sha256(ROOT / job["audio"]))
        atomic_json(out / "evaluation.json",report)
        reports.append(report)
    result = {"mode":"offline completed recording and cached second-listen; no live browser measurement",
              "songs":reports,"correct_line_coverage":sum(r["correct_seconds"] for r in reports)/sum(r["sung_seconds"] for r in reports),
              "line_count":sum(r["line_count"] for r in reports),"unacquired_lines":sum(r["unacquired_lines"] for r in reports),
              "batch_pipeline_seconds":meta["pipeline_seconds"],"ctm_sha256":meta["ctm_sha256"],
              "evaluator_sha256":sha256(Path(__file__)),"timeline_evaluator_sha256":sha256(HERE.parent / "online-ctc/timeline.py")}
    atomic_json(directory / "evaluation.json",result)
    print(json.dumps({k:v for k,v in result.items() if k != "songs"}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory",type=Path,required=True)
    a = p.parse_args()
    export(a.directory)
