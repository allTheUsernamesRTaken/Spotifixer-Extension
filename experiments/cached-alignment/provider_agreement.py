"""Compare completed-recording predictions with independent provider LRC starts.

This is timing agreement, not manually annotated accuracy. Exact normalized line
matches are paired monotonically; differently split or unmatched lines remain
in the reported denominators. Reference lyrics never enter alignment inference.
"""
import argparse
from difflib import SequenceMatcher
import hashlib
import json
import math
from pathlib import Path
import re
import statistics


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize(text):
    return ''.join(c for c in text.casefold() if c.isalnum())


def compare(cache, provider):
    offset = re.search(r'\[offset:([+-]?\d+)\]', provider['syncedLyrics'], re.I)
    offset = int(offset[1]) / 1000 if offset else 0
    reference = []
    for line in provider['syncedLyrics'].splitlines():
        tags = list(re.finditer(r'\[(\d+):(\d+(?:\.\d+)?)\]', line))
        text = re.sub(r'\[[^\]]*\]', '', line).strip()
        if not text:
            continue
        for tag in tags:
            reference.append({'text': text, 'start': 60 * int(tag[1]) + float(tag[2]) - offset})
    reference.sort(key=lambda line: line['start'])
    predicted = cache['segments']
    matches, errors = [], []
    matcher = SequenceMatcher(None, [normalize(s['text']) for s in predicted],
                              [normalize(s['text']) for s in reference], autojunk=False)
    for block in matcher.get_matching_blocks():
        for i in range(block.size):
            pi, ri = block.a + i, block.b + i
            p, r = predicted[pi], reference[ri]
            delta = p['start'] - r['start'] if p.get('enabled', True) and p['start'] is not None else None
            matches.append({'predicted_line': pi, 'reference_line': ri, 'start_delta_seconds': delta})
            if delta is not None:
                errors.append(abs(delta))
    ordered = sorted(errors)
    percentile = lambda fraction: ordered[max(0, math.ceil(len(ordered) * fraction) - 1)] if ordered else None
    return {'mode': 'independent provider start-time agreement; not manual ground truth',
            'matching': 'monotonic exact normalized whole lines; unmatched lines not scored as correct',
            'provider_id': provider.get('id'), 'prediction_lines': len(predicted),
            'provider_lines': len(reference), 'matched_lines': len(matches), 'matched_timed_lines': len(errors),
            'absolute_start_delta_seconds': {'median': statistics.median(errors) if errors else None,
                'p95_nearest_rank': percentile(.95), 'max': max(errors) if errors else None},
            'matches': matches}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--provider', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = compare(json.loads(args.cache.read_text(encoding='utf-8')),
                     json.loads(args.provider.read_text(encoding='utf-8')))
    result['inputs'] = {name: {'path': str(path), 'sha256': sha(path)}
                        for name, path in [('cache', args.cache), ('provider', args.provider)]}
    with args.output.open('x', encoding='utf-8') as out:
        json.dump(result, out, indent=2, allow_nan=False)
    print(json.dumps({key: value for key, value in result.items() if key not in ['matches', 'inputs']}))
