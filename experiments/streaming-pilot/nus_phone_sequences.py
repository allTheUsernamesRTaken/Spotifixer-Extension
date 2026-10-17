"""Ordered human phone targets for CTC, separate from dense center labels.

Never collapse frame labels into a transcript: adjacent identical annotated
phones remain separate tokens. Ambiguous/unknown crops retain their dense CE
mask but get no sequence target. Original source intervals are not repaired.
"""
from functools import lru_cache
import numpy as np
from nus48e import CLASSES,parse_annotations,label_centers
from model import STRIDE,RECEPTIVE,SAMPLE_RATE


def sequence_target(rows,left,right,centers,dense_labels):
    if not 0<=left<right:raise ValueError('Invalid received crop extent')
    labels,known=label_centers(rows,centers)
    if not np.array_equal(labels,dense_labels):raise ValueError('Original human dense frame source changed')
    if not known.all():return None,'unknown_or_ambiguous_frame_centers'
    acoustic=[]
    for index,row in enumerate(rows):
        start,end=row['start'],row['end']
        if row['phone']=='sp':
            if end>start and start<right and end>left:return None,'nonzero_word_marker_unknown'
            continue
        if end==start:
            if left-.02<=start<=right+.02:return None,'zero_duration_phone_near_crop'
            continue
        if start<right and end>left:acoustic.append((index,row))
    cursor=left;tokens=[];identities=[]
    for index,row in acoustic:
        start,end=row['start'],row['end']
        if start>cursor+1e-4:return None,'unannotated_source_gap'
        if start<cursor-1e-4 and cursor>left:return None,'overlapping_source_phone_intervals'
        overlap=min(right,end)-max(left,start)
        if row['phone']!='sil':
            if overlap<.02 and overlap<end-start-1e-8:return None,'tiny_partial_edge_phone'
            tokens.append(CLASSES.index(row['phone']));identities.append(index)
        cursor=max(cursor,end)
    if cursor<right-1e-4:return None,'unannotated_source_tail'
    minimum=len(tokens)+sum(a==b for a,b in zip(tokens,tokens[1:]))
    if minimum>len(centers):return None,'ctc_repeated_phone_capacity'
    return {'tokens':tokens,'source_interval_indices':identities,'minimum_ctc_frames':minimum},None


class NusPhoneSequences:
    def __init__(self,corpus):self.corpus=corpus

    @lru_cache(maxsize=48)
    def intervals(self,identity):
        song=self.corpus.songs[identity]
        return parse_annotations(song['audio'].with_name('phones.txt').read_text(encoding='utf-8-sig'),song['row']['duration_seconds'])

    def target(self,record):
        first=record['first'];frames=record['frames'];left=first*STRIDE;right=(first+frames-1)*STRIDE+RECEPTIVE
        centers=(left+np.arange(frames)*STRIDE+RECEPTIVE/2)/SAMPLE_RATE
        dense=self.corpus.songs[record['id']]['labels'][first:first+frames]
        return sequence_target(self.intervals(record['id']),left/SAMPLE_RATE,right/SAMPLE_RATE,centers,dense)

    def blank_density_prior(self):
        phones=frames=0
        for identity in self.corpus.splits['train']:
            phones+=sum(row['phone'] not in ('sil','sp') and row['end']>row['start'] for row in self.intervals(identity))
            frames+=int(self.corpus.songs[identity]['known'].sum())
        return float(np.clip(1-phones/max(1,frames),.5,.99)),{'original_train_positive_phone_intervals':phones,'known_train_frames':frames,
            'meaning':'training-only token-density initialization heuristic, not human blank-time labels or calibrated posterior'}
