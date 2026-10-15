"""Measure frame predictions at their actual available/scheduled playback times.

Delay is intentional audible playback delay, not removed inference latency.
Every prediction was computed from received PCM. Reference files are passed
only to score(), never to predict(). Original benchmark scoring stays unchanged.
"""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter
import numpy as np
from decode import HERE, atomic_json, sha256
from tracker import Tracker, Config
from evaluate import distribution, validate_reference_text


def predict(cache, lyrics, config, lag=0):
    meta = json.loads((cache / "run.json").read_text())
    if meta["status"] != "complete":
        raise ValueError("Incomplete cache")
    for name,key in [("emissions.npz","emissions_sha256"),("updates.json","updates_sha256")]:
        if sha256(cache / name) != meta[key]:
            raise ValueError("Acoustic cache hash mismatch")
    with np.load(cache / "emissions.npz") as data:
        probs,times = data["log_probs"],data["times"]
    updates = json.loads((cache / "updates.json").read_text())
    from lag_tracker import LagTracker
    tracker = LagTracker(lyrics,meta["labels"],config,lag) if lag else Tracker(lyrics, meta["labels"], config)
    available, events, service = 0., [], []
    for sequence, update in enumerate(updates):
        first,last = update["offset"], update["offset"]+update["frames"]
        tick = perf_counter()
        result = tracker.accept(probs[first:last],times[first:last], update["prefix_end"], collect_timeline=True)
        elapsed = perf_counter()-tick+update["acoustic_seconds"]+update.get("preprocess_seconds",0)
        available = max(available, update["prefix_end"]) + elapsed
        service.append({"prefix_end": update["prefix_end"],"service_seconds":elapsed,"available_at":available})
        for prediction in result["timeline"]:
            events.append({"source_prefix_end":update["prefix_end"],"compute_available_at":available, **prediction})
    return events,service,meta


def schedule(events, delay):
    if not math.isfinite(delay) or delay < 0:
        raise ValueError("Nonnegative finite playback delay required")
    result = [{**x,"visible_at":max(x["compute_available_at"],x["model_time"]+delay)} for x in events]
    # Predictions for an old frame arriving together cannot overwrite a newer
    # frame at that same delivery time. Keep the final prediction in that batch.
    collapsed = []
    for event in result:
        if collapsed and event["visible_at"] == collapsed[-1]["visible_at"]:
            collapsed[-1] = event
        else:
            collapsed.append(event)
    return collapsed


def score(events, reference, duration, delay):
    previous_time,previous_frame,previous_prefix,previous_compute = -1.,-1.,-1.,-1.
    for e in events:
        values = [e[k] for k in ["visible_at","model_time","source_prefix_end","compute_available_at"]]
        if (not all(math.isfinite(x) for x in values)
            or not 0 <= e["model_time"] <= e["source_prefix_end"] <= duration + 1e-5
            or e["model_time"] <= previous_frame or e["source_prefix_end"] < previous_prefix
            or e["compute_available_at"] < max(e["source_prefix_end"],previous_compute)
            or e["visible_at"] < max(e["compute_available_at"],e["model_time"]+delay,previous_time)
            or e["line_index"] is not None and not 0 <= e["line_index"] < len(reference)):
            raise ValueError("Invalid causal playback timeline")
        previous_time,previous_frame,previous_prefix,previous_compute = values[0],values[1],values[2],values[3]
    for line in reference:
        if not 0 <= line["start"] < line["end"] <= duration+.05:
            raise ValueError("Invalid reference interval")
    intervals = [(x["visible_at"], min(duration+delay,events[i+1]["visible_at"] if i+1<len(events) else duration+delay),x["line_index"])
                 for i,x in enumerate(events) if x["visible_at"] < duration+delay]
    per_line,delays = [],[]
    correct,predicted,sung = 0.,0.,0.
    for index,line in enumerate(reference):
        start,end = line["start"]+delay,line["end"]+delay
        length = end-start
        hit,active,stretches = 0.,0.,[]
        for left,right,guess in intervals:
            a,b = max(start,left),min(end,right)
            if b <= a:
                continue
            if guess is not None:
                active += b-a
            if guess == index:
                hit += b-a
                if stretches and abs(stretches[-1][1]-a) < 1e-7:
                    stretches[-1][1] = b
                else:
                    stretches.append([a,b])
        acquisition = next((a-start for a,b in stretches if b-a+1e-7 >= min(1.,length)),None)
        if acquisition is not None:
            delays.append(acquisition)
        per_line.append({"line_index":index,"coverage":hit/length,"correct_seconds":hit,
                         "sung_seconds":length,"predicted_seconds":active,"stable_acquisition_delay":acquisition})
        correct,predicted,sung = correct+hit,predicted+active,sung+length
    return {"mode":"first-listen causal replay" if delay == 0 else "intentional delayed playback causal replay",
            "playback_delay_seconds":delay,"sung_seconds":sung,"correct_seconds":correct,
            "predicted_sung_seconds":predicted,"correct_line_coverage":correct/sung if sung else None,
            "accuracy_when_predicting":correct/predicted if predicted else None,
            "sung_abstention_rate":1-predicted/sung if sung else None,"unacquired_lines":len(reference)-len(delays),
            "line_count":len(reference),"stable_acquisition_delay_seconds":distribution(delays),"per_line":per_line}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--lyrics", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--bonus", type=float, default=2)
    p.add_argument("--deletion", type=float, default=3)
    p.add_argument("--lag", type=float, default=0)
    a = p.parse_args()
    lines = [x.strip() for x in a.lyrics.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
    config = Config(token_bonus=a.bonus,deletion_cost=a.deletion)
    a.output.mkdir(parents=True,exist_ok=False)
    import shutil
    (a.output/"source").mkdir()
    for name in ["timeline.py","lag_tracker.py","tracker.py"]:
        shutil.copyfile(HERE/name,a.output/"source"/name)
    events,service,meta = predict(a.cache,lines,config,a.lag)
    reference = json.loads(a.reference.read_text())
    validate_reference_text(reference,lines)
    reports = [score(schedule(events,delay),reference,meta["audio_info"]["duration_seconds"],delay) for delay in [0.,1.5,3.,5.,8.]]
    result = {"config":config.as_dict(),"lag_seconds":a.lag,"cache_sha256":sha256(a.cache/"run.json"),"lyrics_sha256":sha256(a.lyrics),
              "tracker_sha256":sha256(HERE/"tracker.py"),"evaluator_sha256":sha256(Path(__file__)),
              "service_seconds":distribution([x["service_seconds"] for x in service]),
              "end_to_end_seconds":distribution([x["available_at"]-x["prefix_end"] for x in service]),
              "real_time_factor":sum(x["service_seconds"] for x in service)/meta["audio_info"]["duration_seconds"],
              "reports":reports}
    atomic_json(a.output/"evaluation.json",result)
    atomic_json(a.output/"predictions.json",events)
    print(json.dumps({"rtf":result["real_time_factor"],"reports":[{k:r[k] for k in ["playback_delay_seconds","correct_line_coverage","accuracy_when_predicting","unacquired_lines"]} for r in reports]}))
