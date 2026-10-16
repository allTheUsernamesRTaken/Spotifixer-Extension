"""Replay received partial alignments against an explicitly delayed audio clock.

Prediction accepts no annotation path. A separate evaluation stage can use the
heard-clock quality view; model compute/queue and deliberate delay stay separate.
"""
import argparse
from bisect import bisect_right
import hashlib
import json
import math
from pathlib import Path
import shutil
import time


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def intervals(observation, word_ids, line_for_word):
    if not observation.get('word_times_ok'):
        return []
    words=observation['word_times']
    if [w[0] for w in words] != word_ids[:len(words)] or len(words)>len(word_ids):
        raise ValueError('Partial word alignment changes supplied lyrics')
    previous=0.
    for _,start,end in words:
        if not (math.isfinite(start) and math.isfinite(end) and
                previous<=start<=end<=observation['prefix_end']+1/16000):
            raise ValueError('Partial word times exceed received audio or overlap')
        previous=end
    complete=[]
    for line in sorted(set(line_for_word)):
        indices=[i for i,value in enumerate(line_for_word) if value==line]
        first,last=indices[0],indices[-1]
        if last>=len(words): break
        start,end=words[first][1],words[last][2]
        if end>start: complete.append((start,end,line))
    return complete


def pick(observations, available, wall_time, heard_position):
    index=bisect_right(available,wall_time)-1
    if index<0: return None,None
    observation=observations[index]
    if observation['prefix_end']>wall_time+1/16000:
        raise ValueError('An observation consumed audio from the future')
    for start,end,line in observation['complete_intervals']:
        if start<=heard_position<end:
            return line,observation
    return None,observation


def predict(source,output,delay):
    if delay not in (0.,15.,30.): raise ValueError('Use a frozen study delay')
    meta=json.loads((source/'run.json').read_text())
    if meta['status']!='complete' or not meta.get('partial_word_times') or meta.get('score_memory_seconds'):
        raise ValueError('A complete cumulative partial-word run is required')
    if digest(source/'events.jsonl')!=meta['events_sha256']:
        raise ValueError('Source observations changed')
    observations=[json.loads(s) for s in (source/'events.jsonl').read_text().splitlines()]
    flush=json.loads((source/'flush.json').read_text())
    if flush.get('input_finished'):
        observations.append(flush)
    available=[]
    for observation in observations:
        at=observation['available_at']
        if not math.isfinite(at) or (available and at<available[-1]) or at<observation['prefix_end']:
            raise ValueError('Noncausal source availability')
        observation['complete_intervals']=intervals(observation,meta['word_ids'],meta['line_for_word'])
        available.append(at)
    output.mkdir(parents=True,exist_ok=False)
    (output/'source').mkdir()
    shutil.copyfile(Path(__file__),output/'source/delayed.py')
    duration=meta['audio_info']['duration_seconds']
    with (output/'decisions.jsonl').open('x') as decisions,(output/'events.jsonl').open('x') as quality:
        for sequence in range(math.ceil(duration/.24)):
            heard=min(duration,(sequence+1)*.24)
            wall=heard+delay
            tick=time.perf_counter()
            line,observed=pick(observations,available,wall,heard)
            elapsed=time.perf_counter()-tick
            decision={'sequence':sequence,'heard_position':heard,'wall_time':wall,
                'decision_available_at_wall':wall+elapsed,'line_index':line,
                'received_prefix_end':observed['prefix_end'] if observed else None,
                'source_available_at_wall':observed['available_at'] if observed else None,
                'selection_seconds':elapsed,'intentional_playback_delay_seconds':delay}
            decisions.write(json.dumps(decision,allow_nan=False)+'\n')
            # Only a heard-clock quality view for the unchanged interval scorer.
            # Its inference fields describe selection, not acoustic inference.
            event={'sequence':sequence,'prefix_end':heard,'window_start':0.,'window_end':heard,
                'inference_start':heard,'inference_seconds':elapsed,'service_seconds':elapsed,
                'queue_seconds':0.,'available_at':heard+elapsed,'line_index':line,
                'boundary':None,'revisions':[]}
            quality.write(json.dumps(event,allow_nan=False)+'\n')
    report={**meta,'mode':'heard-clock quality view of causal partial alignments; deliberate delayed audio replay',
        'intentional_playback_delay_seconds':delay,'source':str(source.resolve()),
        'source_events_sha256':digest(source/'events.jsonl'),'source_flush_sha256':digest(source/'flush.json'),
        'events_sha256':digest(output/'events.jsonl'),'decisions_sha256':digest(output/'decisions.jsonl'),
        'quality_view_limits':'prefix_end is heard position, not received PCM; service here is selection only. Acoustic delivery/queue stays in source run. This is replay, not live audio buffering.'}
    (output/'run.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'predicted':str(output),'delay':delay}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--delay',type=float,required=True)
    args=p.parse_args()
    predict(args.source,args.output,args.delay)
