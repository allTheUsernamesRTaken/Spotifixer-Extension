"""Experimental annotation-free support check for completed-recording timings.

Raw aligned acoustic scores are not calibrated confidence probabilities. Only
within-song outliers are withheld; boundaries and supplied text never change.
"""
import math
from pathlib import Path
import re
import statistics

PROFILE = 'NUS acoustic outliers v1'


def read_scores(path):
    path = Path(path)
    if path.stat().st_size > 64*1024**2:
        raise ValueError('Acoustic score file exceeds local bound')
    result = {}
    for match in re.finditer(r'(\S+)\s+\[([^\]]*)\]', path.read_text()):
        values = [float(value) for value in match[2].split()]
        if match[1] in result or not values or not all(math.isfinite(v) for v in values):
            raise ValueError('Invalid or duplicate acoustic scores')
        result[match[1]] = values
    if not result:
        raise ValueError('Missing acoustic scores')
    return result


def apply(segments, acoustic, duration):
    if not acoustic or abs(len(acoustic)*.03-duration) > .12 or not all(math.isfinite(x) for x in acoustic):
        raise ValueError('Acoustic frames differ from completed recording')
    means = {}
    for index, segment in enumerate(segments):
        if not segment['enabled']:
            continue
        start,end = segment['start'],segment['end']
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= duration+.05):
            raise ValueError('Invalid supported line interval')
        values = acoustic[int(start/.03):min(len(acoustic),math.ceil(end/.03))]
        if not values:
            raise ValueError('Supported line has no acoustic frames')
        means[index] = statistics.fmean(values)
    fence = None
    candidates = []
    if len(means) >= 4:
        q1,_,q3 = statistics.quantiles(means.values(),n=4,method='inclusive')
        fence = q1-1.5*(q3-q1)
        candidates = [i for i in sorted(means,key=lambda i:(means[i],i)) if means[i] < fence]
    rejected = set(candidates[:math.floor(.05*len(means))])
    result = [{**line,'enabled':line['enabled'] and i not in rejected,
        'mean_aligned_acoustic_score':means.get(i),
        'reason':'acoustic_outlier' if i in rejected else line.get('reason')} for i,line in enumerate(segments)]
    return result, {'profile':PROFILE,'supported_before':len(means),'withheld_lines':sorted(rejected),
                    'lower_tukey_fence':fence,'line_budget_fraction':.05}
