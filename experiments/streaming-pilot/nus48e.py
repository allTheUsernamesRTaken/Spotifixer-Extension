"""Original manually annotated NUS-48E sung phones; no spoken auto-alignments."""
import math
import numpy as np

PHONES=tuple('AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW B CH D DH F G HH JH K L M N NG P R S SH T TH V W Y Z ZH'.split())
CLASSES=('sil',)+PHONES


def parse_annotations(text,duration=None):
    rows=[];previous=0.
    for number,line in enumerate(text.lstrip('\ufeff').splitlines(),1):
        if not line.strip():continue
        fields=line.split()
        if len(fields)!=3:raise ValueError(f'Expected start/end/phone at row{number}')
        left,right=map(float,fields[:2]);phone=fields[2].upper()
        if phone in ('SIL','SP'):phone=phone.lower()
        if (not math.isfinite(left+right) or left<0 or right<left
                or phone not in CLASSES+('sp',)):
            raise ValueError(f'Invalid time or unknown phone at row{number}')
        if duration is not None and right>duration+.002:raise ValueError('Phone time exceeds paired audio')
        flags=[]
        if phone=='sp' and right>left:flags.append('nonzero_word_marker_unknown_acoustic_span')
        if phone=='sp' and left<previous:flags.append('word_marker_listed_after_later_phone')
        if phone!='sp' and left<previous:flags.append('sub0.1ms_boundary_overlap_preserved')
        if phone!='sp' and left<previous-1e-4:
            flags[-1]='overlapping_acoustic_intervals_mask_shared_centers'
        if phone!='sp' and right==left:flags.append('zero_duration_phone_mask_neighborhood_before_training')
        rows.append({'start':left,'end':right,'phone':phone,'flags':flags})
        if phone!='sp':previous=max(previous,right)
    if not rows or not any(r['phone'] not in ('sil','sp') and r['end']>r['start'] for r in rows):raise ValueError('No sung phones')
    return rows


def label_centers(rows,centers,zero_radius=.02):
    """Human frame targets; overlaps/gaps/zero-phone neighborhoods stay unknown.

    Standard center labels, not inferred exact speech/lyric boundaries. Word
    markers have no acoustic class. Source intervals are never clipped/reordered.
    """
    centers=np.asarray(centers,dtype=np.float64)
    if centers.ndim!=1 or not np.isfinite(centers).all() or np.any(centers<0) or np.any(np.diff(centers)<=0) or zero_radius<0:
        raise ValueError('Expected chronological frame centers')
    labels=np.full(len(centers),-100,dtype=np.int64);count=np.zeros(len(centers),dtype=np.int64)
    ambiguous=np.zeros(len(centers),dtype=bool)
    for row in rows:
        if row['phone']=='sp':
            if row['end']>row['start']:ambiguous|=(centers>=row['start'])&(centers<row['end'])
            continue
        if row['phone'] not in CLASSES:raise ValueError('Unknown source phone')
        if row['start']==row['end']:
            ambiguous|=np.abs(centers-row['start'])<=zero_radius
            continue
        inside=(centers>=row['start'])&(centers<row['end'])
        count[inside]+=1;labels[inside]=CLASSES.index(row['phone'])
    known=(count==1)&~ambiguous;labels[~known]=-100
    return labels,known
