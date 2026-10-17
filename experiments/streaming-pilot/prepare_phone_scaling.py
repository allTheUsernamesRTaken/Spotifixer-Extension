"""Freeze nested real-mixture supervision pools before any scaling fit.

Only the additional human-word/real-vocal pool changes. Original NUS supervision,
background augmentation, initialization and tracking must stay fixed in fits.
Counts are source recordings, not independent human phone-time annotations.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from data import atomic_json,sha256


def pools(manifest,rows,sizes=(20,40)):
    songs={row['id']:row for row in manifest['songs']}
    identities={row['id'] for row in rows}
    if not identities or any(identity not in songs or songs[identity]['split']!='train' for identity in identities):
        raise ValueError('Scaling input must contain only accepted training songs')
    by_artist=defaultdict(list)
    rank=lambda value:hashlib.sha256(('spotifixer-phone-scale-v1:'+value).encode()).hexdigest()
    for identity in identities:by_artist[songs[identity]['artist_key']].append(identity)
    artists=sorted(by_artist,key=rank)
    for artist in artists:by_artist[artist].sort(key=lambda identity:rank(songs[identity]['title']))
    ordered=[]
    # Spread early pools across artists before taking another recording from
    # the same artist. Ranking depends on source identity, never dev quality.
    for index in range(max(map(len,by_artist.values()))):
        ordered.extend(by_artist[artist][index] for artist in artists if index<len(by_artist[artist]))
    reports=[]
    for size in sorted({*sizes,len(ordered)}):
        if not 1<=size<=len(ordered):raise ValueError('Scaling size outside source pool')
        selected=set(ordered[:size]);chosen=[row for row in rows if row['id'] in selected]
        reports.append({'songs':size,'song_ids':ordered[:size],'artists':len({songs[i]['artist_key'] for i in selected}),
            'sections':len(chosen),'text_sections':sum(bool(row['text']) for row in chosen),
            'text_section_seconds':sum((row['right']-row['left'])/16000 for row in chosen if row['text']),
            'gap_section_seconds':sum((row['right']-row['left'])/16000 for row in chosen if not row['text']),
            'canonical_phones':sum(len(row['targets']) for row in chosen)})
    return reports


def prepare(args):
    if args.output.exists():raise FileExistsError('Preserve preregistered pools')
    manifest=json.loads(args.manifest.read_text());rows=json.loads(args.train_rows.read_text())
    if manifest['status']!='complete':raise ValueError('Incomplete source')
    report={'schema':1,'status':'prepared_NOT_TRAINED','source_sha256':sha256(Path(__file__)),
        'manifest_sha256':sha256(args.manifest),'train_rows_sha256':sha256(args.train_rows),
        'selection':'nested deterministic artist-first round robin, no dev/test references or outcome-based selection',
        'pools':pools(manifest,rows),
        'comparison':'vary additional real-mixture author-word/vocal supervision only; fixed original own overlay3250 parent, NUS36 frame anchors/backgrounds/tracker/selector',
        'measurement':'report actual sampled target/prefix seconds, repetitions, elapsed compute, held-out diagnostics AND received highlighting; same updates do not imply same audio exposure',
        'limits':'20/40/full is within-source pilot, not proof about200/1000songs; added artists and recordings jointly change diversity; source human sections remain coarse; no timed phone gold'}
    atomic_json(args.output,report);print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','train-rows','output'):parser.add_argument('--'+name,type=Path,required=True)
    prepare(parser.parse_args())
