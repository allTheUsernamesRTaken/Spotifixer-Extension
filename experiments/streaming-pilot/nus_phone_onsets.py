"""Causal frame targets derived directly from original human phone starts.

Each positive phone marks the first20ms frame center inside its original interval.
These are derived onset-event labels, not human CTC blank labels or changed times.
Short/unresolvable/ambiguous source events mask nearby event supervision only;
the original dense phone labels and all original intervals remain unchanged.
"""
from functools import lru_cache
import numpy as np
from model import STRIDE,RECEPTIVE,SAMPLE_RATE
from nus48e import CLASSES,label_centers
from nus_phone_sequences import NusPhoneSequences


def onset_targets(rows,centers,dense):
    centers=np.asarray(centers,dtype=np.float64);labels,known=label_centers(rows,centers)
    if not np.array_equal(labels,dense):raise ValueError('Original dense-phone source changed')
    events=np.zeros(len(centers),dtype=np.float32);mask=known.copy();candidates=[];excluded=[]
    for index,row in enumerate(rows):
        if row['phone'] in ('sil','sp') or row['end']<=row['start']:continue
        first=int(np.searchsorted(centers,row['start'],side='left'))
        reason=None
        if first==len(centers) or centers[first]>=row['end']:reason='no_frame_center_inside_original_phone'
        elif 'overlapping_acoustic_intervals_mask_shared_centers' in row.get('flags',[]):reason='ambiguous_source_onset_overlap'
        elif not known[first] or labels[first]!=CLASSES.index(row['phone']):reason='ambiguous_original_onset_center'
        if reason:
            mask[np.abs(centers-row['start'])<=.02]=False
            excluded.append({'source_interval_index':index,'reason':reason});continue
        candidates.append({'source_interval_index':index,'frame':first,'source_start':row['start'],
            'center_seconds':float(centers[first]),'delay_seconds':float(centers[first]-row['start'])})
    accepted=[]
    for row in candidates:
        if not mask[row['frame']]:
            excluded.append({'source_interval_index':row['source_interval_index'],'reason':'neighboring_unresolvable_event_mask'})
        else:events[row['frame']]=1.;accepted.append(row)
    return events,mask,{'accepted':accepted,'excluded':excluded,
        'meaning':'one positive at first original20ms center in each represented phone; same-phone adjacent source intervals stay distinct'}


class NusPhoneOnsets:
    def __init__(self,corpus):self.corpus=corpus;self.original=NusPhoneSequences(corpus)

    @lru_cache(maxsize=48)
    def recording(self,identity):
        dense=self.corpus.songs[identity]['labels']
        centers=(np.arange(len(dense))*STRIDE+RECEPTIVE/2)/SAMPLE_RATE
        return onset_targets(self.original.intervals(identity),centers,dense)

    def target(self,record):
        events,mask,_=self.recording(record['id']);first=record['first'];last=first+record['frames']
        return events[first:last].copy(),mask[first:last].copy()

    def training_statistics(self):
        positive=known=0
        for identity in self.corpus.splits['train']:
            events,mask,_=self.recording(identity);positive+=int(events[mask].sum());known+=int(mask.sum())
        negative=known-positive
        if min(positive,negative)<=0:raise ValueError('Require original train event and nonevent frames')
        return {'positive_events':positive,'negative_frames':negative,'known_frames':known,
            'positive_weight':negative/positive,'initial_onset_prior':positive/known,
            'meaning':'training-only derived boundary counts; weighted BCE log odds corrected by log(positive_weight) at inference, not certified probability calibration'}
