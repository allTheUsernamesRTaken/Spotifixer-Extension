"""Freeze aggregate training-only dwell/prior statistics for a dense-phone HMM."""
import argparse
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from data import HERE,atomic_json,sha256
from nus48e import CLASSES,parse_annotations
from nus48e_corpus import NusCorpus
from train_phone_ce import class_weights


def prepare(args):
    corpus=NusCorpus(args.corpus,args.audit);duration=defaultdict(list);counts=corpus.class_counts()
    for identity in corpus.splits['train']:
        song=corpus.songs[identity];path=song['audio'].with_name('phones.txt')
        rows=parse_annotations(path.read_text(encoding='utf-8-sig'),song['row']['duration_seconds'])
        for row in rows:
            if row['phone']!='sp' and row['end']>row['start'] and not row['flags']:
                duration[row['phone']].append(row['end']-row['start'])
    # Geometric mean dwell on the20ms frame clock. Any source lacking a phone
    # uses an explicit neutral100ms fallback, never a dev/test estimate.
    mean=np.array([np.mean(duration[phone]) if duration[phone] else .1 for phone in CLASSES])
    prior=(counts+.5)/(counts.sum()+len(counts)*.5)
    result={'schema':1,'classes':CLASSES,'class_counts':counts.tolist(),'class_prior':prior.tolist(),
        'class_weights':class_weights(counts).tolist(),'mean_phone_duration_seconds':mean.tolist(),
        'phone_interval_counts':{phone:len(duration[phone]) for phone in CLASSES},
        'stay_probabilities':np.clip(1-.02/np.maximum(.02,mean),.5,.995).tolist(),
        'meaning':'aggregate original human training-phone durations and priors only; no evaluation audio/text/times or future song duration',
        'duration_policy':'geometric dwell,mean original positive unflagged intervals;stay clipped.5..995; absent phones100msfallback',
        'prior_policy':'frame counts with.5 pseudocount; CE weights separately recorded for posterior correction',
        'prepared_manifest_sha256':corpus.manifest_sha256,'audit_sha256':corpus.audit_sha256,
        'training_ids':corpus.splits['train'],'source_sha256':sha256(__file__)}
    if args.output.exists():raise FileExistsError('Preserve frozen statistics')
    atomic_json(args.output,result);print(json.dumps({'statistics':str(args.output),'training_recordings':len(corpus.splits['train'])}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus',type=Path,required=True);parser.add_argument('--audit',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);prepare(parser.parse_args())
