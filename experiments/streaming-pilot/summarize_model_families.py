"""Assemble frozen family comparisons without re-running inference or tuning.

Precision-constrained coverage is a descriptive maximum among six already
reported filters on exposed regression data, not a chosen deployment threshold.
No interpolation, averaged precision or claim of independent generalization.
"""
import argparse
import json
from pathlib import Path
from data import atomic_json, sha256
from recovery import utc_now


def summarize(evidence, output):
    if output.exists() or output.with_suffix('.md').exists():
        raise FileExistsError('Preserve frozen family review')
    files = {
        'encoder': 'full-encoder-five-received-v1.json',
        'onset': 'onset-profile-five-received-v1.json',
        'scaling': 'onset-scaling-five-received-v1.json',
        'baseline': 'fixed-phone-selectivity-review-v1.json',
    }
    receipts = {key: json.loads((evidence / name).read_text()) for key, name in files.items()}
    rows = []
    for song in receipts['baseline']['baseline']:
        rows.append({'song': song['id'], 'family': 'older NUS', 'filters': song['rows']})
    for kind in ('encoder', 'onset', 'scaling'):
        for song in receipts[kind]['songs']:
            for arm in song['arms']:
                rows.append({'song': song['id'], 'family': kind + '/' + arm['arm'],
                             'filters': arm['fixed_selectivity']['rows']})
    identities = ['jam01', 'jam02', 'eval01', 'eval05', 'fresh08']
    for row in rows:
        points = row.pop('filters')
        if len(points) != 6 or points[0]['minimum_conditional_mass'] != 0:
            raise ValueError('Expected the six frozen filters, including unfiltered')
        row['raw'] = {key: points[0][key] for key in ('correct_line_coverage', 'display_precision', 'unacquired_lines')}
        row['precision_frontier'] = {}
        for target in (.8, .9):
            valid = [p for p in points if p['display_precision'] is not None and p['display_precision'] >= target
                     and p['displayed_seconds'] > 0]
            best = max(valid, key=lambda p: p['correct_line_coverage']) if valid else None
            row['precision_frontier'][str(target)] = best
    report = {'schema': 1, 'recorded_at': utc_now(), 'source_sha256': sha256(Path(__file__)),
              'receipt_sha256': {kind: sha256(evidence / name) for kind, name in files.items()},
              'rows': rows,
              'limits': 'previously exposed five-song regressions; descriptive precision-constrained maximum among six frozen filters, no deployment choice or interpolation; source models/grids/PCM/startup differ; actual prediction clocks retained, filter cost unmeasured; not a pure architecture, data-scaling or initialization control'}
    families = list(dict.fromkeys(row['family'] for row in rows))
    if len(rows) != len(identities) * len(families) or len({(r['family'], r['song']) for r in rows}) != len(rows):
        raise ValueError('Incomplete/duplicate family comparison')
    lines = ['# Frozen received highlighting comparison', '', report['limits'], '',
             'Values are correct-line coverage / all-display precision (%).', '',
             '| Family | ' + ' | '.join(identities) + ' |', '|---|' + '---:|' * len(identities)]
    for family in families:
        selected = [next(r for r in rows if r['family'] == family and r['song'] == song) for song in identities]
        lines.append('| ' + family + ' | ' + ' | '.join(f"{r['raw']['correct_line_coverage']*100:.1f} / {r['raw']['display_precision']*100:.1f}" for r in selected) + ' |')
    for target in ('0.8', '0.9'):
        lines += ['', f'Coverage at at least {float(target)*100:.0f}% precision among the six reported filters (%).',
                  'A dash means no nonempty reported point reaches that precision.', '',
                  '| Family | ' + ' | '.join(identities) + ' |', '|---|' + '---:|' * len(identities)]
        for family in families:
            selected = [next(r for r in rows if r['family'] == family and r['song'] == song)['precision_frontier'][target] for song in identities]
            lines.append('| ' + family + ' | ' + ' | '.join('—' if r is None else f"{r['correct_line_coverage']*100:.1f}" for r in selected) + ' |')
    atomic_json(output, report)
    output.with_suffix('.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({'rows': len(rows), 'families': families, 'output': str(output)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    summarize(args.evidence, args.output)
