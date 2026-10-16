"""Freeze the 200-song research pilot; no test text/timestamps enter selection.

Large metadata/audio stay ignored. Historical cohorts and receipts are read-only.
This is a small resumable batch, not a scheduler. Use --acquire separately.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
from time import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NUS = HERE.parent / 'online-nus'
sys.path.insert(0, str(NUS))
sys.path.insert(0, str(HERE.parent / 'streaming-alignment'))
from inventory_muljam import normalized, track_id
from recovery import atomic_json, sha256

OLD = NUS / 'results/muljam-cohort-v1'
INVENTORY = NUS / 'results/muljam-inventory-v1'
SEED = 'spotifixer-custom-streaming-pilot-20261016-v1'


def rank(value):
    return hashlib.sha256((SEED + str(value)).encode()).hexdigest()


def freeze(output, deadline):
    if time() >= deadline:
        raise TimeoutError('Work-period deadline')
    if (output / 'selection.json').exists():
        raise FileExistsError('Selection is immutable; acquire or use a fresh output')
    inventory = json.loads((INVENTORY / 'inventory.json').read_text(encoding='utf-8'))
    old = json.loads((OLD / 'selection.json').read_text(encoding='utf-8'))
    for receipt in inventory['metadata']:
        if sha256(INVENTORY / 'metadata' / receipt['file']) != receipt['sha256']:
            raise ValueError('Pinned source metadata changed')
    candidates = {row['track_id']: row for row in inventory['candidates']}
    songs, names, artists, texts = [], set(), set(), set()

    def add(row, split):
        text = '\n'.join(' '.join(line['wrd'].split()) for line in row['weak_lines'])
        artist_name = normalized(row['artist'])
        text_hash = hashlib.sha256(normalized(text).encode()).hexdigest()
        if row['artist_id'] in artists or artist_name in names or text_hash in texts:
            return False
        artists.add(row['artist_id']); names.add(artist_name); texts.add(text_hash)
        songs.append({**{key: row[key] for key in ('track_id', 'artist_id', 'artist', 'title', 'duration', 'file', 'audio_url', 'license')},
                      'id': f'mj{row["track_id"]}', 'split': split, 'lyrics': text,
                      'lyrics_sha256': hashlib.sha256(text.encode()).hexdigest(),
                      'weak_lines': [{'start': float(line['start']), 'end': float(line['end']), 'text': ' '.join(line['wrd'].split())}
                                     for line in row['weak_lines']],
                      'label_status': 'unreviewed_model_generated'})
        return True

    # Preserve existing dev identities, then choose fresh dev artists before
    # extending the old training pool. Selection uses metadata, never model scores.
    for row in old['songs']:
        if row['split'] == 'valid' and not add(candidates[row['track_id']], 'valid'):
            raise ValueError('Old validation collision')
    old_artists = {row['artist_id'] for row in old['songs']}
    ordered = sorted((row for row in candidates.values() if row['split'] == 'train'), key=lambda row: rank(row['track_id']))
    for row in ordered:
        if row['artist_id'] not in old_artists:
            add(row, 'valid')
        if sum(song['split'] == 'valid' for song in songs) == 20:
            break
    for row in old['songs']:
        if row['split'] == 'train' and not add(candidates[row['track_id']], 'train'):
            raise ValueError('Old training collision')
    for row in ordered:
        if sum(song['split'] == 'train' for song in songs) >= 200:
            break
        add(row, 'train')
    if Counter(row['split'] for row in songs) != {'valid': 20, 'train': 200}:
        raise ValueError('Insufficient artist-disjoint pilot')

    # Official refined-human test partition: read only file identity and language.
    # Never serialize or consume its lyrics/timings before predictions are frozen.
    english_test = set()
    with (INVENTORY / 'metadata/test.meta').open(encoding='utf-8', newline='') as source:
        for row in csv.DictReader(source):
            if row['lang'] == 'en':
                english_test.add(track_id(row['file']))
    with (INVENTORY / 'metadata/raw.tsv').open(encoding='utf-8', newline='') as source:
        raw = {track_id(row['TRACK_ID']): row for row in csv.DictReader(source, delimiter='\t')}
    with (INVENTORY / 'metadata/raw.meta.tsv').open(encoding='utf-8', newline='') as source:
        raw_names = {track_id(row['TRACK_ID']): row for row in csv.DictReader(source, delimiter='\t')}
    from inventory_muljam import read_licenses
    licenses = read_licenses(INVENTORY / 'metadata/audio_licenses.txt')
    heldout, held_artists, held_names = [], set(), set()
    for identity in sorted(english_test, key=rank):
        row = raw[identity]; name = normalized(raw_names[identity]['ARTIST_NAME'])
        if (row['ARTIST_ID'] in artists or name in names or identity in inventory['excluded_prior_track_ids']
                or row['ARTIST_ID'] in inventory['excluded_prior_artist_ids']):
            raise ValueError('Official test overlaps exposed training/regression artists')
        if identity not in licenses or licenses[identity]['code'] not in {'by', 'by-sa', 'by-nc', 'by-nc-sa'}:
            continue
        if row['ARTIST_ID'] in held_artists or name in held_names:
            continue
        held_artists.add(row['ARTIST_ID']); held_names.add(name)
        heldout.append({'id': f'mj{identity}', 'track_id': identity, 'artist_id': row['ARTIST_ID'],
                        'artist': raw_names[identity]['ARTIST_NAME'], 'title': raw_names[identity]['TRACK_NAME'],
                        'duration': float(row['DURATION']), 'license': licenses[identity],
                        'role': 'untouched_artist_held_out; no audio/model/lyrics/timestamp inspection yet'})
    if len(heldout) < 5:
        raise ValueError('Too few untouched English test artists')
    train_ids = [row['id'] for row in songs if row['split'] == 'train']
    total_seconds = sum(row['duration'] for row in songs)
    estimated = int(total_seconds * (32000 + 9000)) + 2 * 1024**3
    if shutil.disk_usage(HERE).free < estimated + 5 * 1024**3:
        raise OSError('Pilot estimate plus 5 GiB operating headroom does not fit')
    output.mkdir(parents=True, exist_ok=True)
    plan = {'schema': 1, 'seed': SEED, 'created_epoch': time(), 'deadline_epoch': deadline,
            'source_sha256': sha256(__file__), 'inventory_sha256': sha256(INVENTORY / 'inventory.json'),
            'old_selection_sha256': sha256(OLD / 'selection.json'),
            'counts': dict(Counter(row['split'] for row in songs)), 'untouched_test_artists': len(heldout),
            'selection': 'old 64 train and 10 dev retained; metadata hash ordering; 10 new dev artists then training extension to 200; one song per artist; no quality-dependent replacements',
            'supervision': 'MulJam v2 model labels, UNREVIEWED; not accurate ground truth; manual listening audit required',
            'research_terms': 'MTG metadata CC BY-NC-SA 4.0; per-track CC attribution retained; local noncommercial research; no publication or rollout authorized',
            'estimated_all_audio_and_initial_outputs_bytes': estimated, 'audio_seconds': total_seconds,
            'scaling_subsets': {'50': train_ids[:50], '200': train_ids}, 'songs': songs}
    atomic_json(output / 'selection.json', plan)
    atomic_json(output / 'heldout-identities.json', {'schema': 1, 'selection_sha256': sha256(output / 'selection.json'),
                'reference_text_and_timestamps_used': False, 'songs': heldout})
    shutil.copyfile(__file__, output / 'data-source.py')
    return plan


def acquire(output, deadline):
    """Reuse verified old assets without rewriting them; fetch exact TAR members."""
    import os
    import fetch_muljam_archive
    plan = json.loads((output / 'selection.json').read_text(encoding='utf-8'))
    old_receipts = json.loads((OLD / 'mirror/audio-receipts.json').read_text(encoding='utf-8'))
    directory = output / 'mirror'; directory.mkdir(exist_ok=True)
    for name in ('train.tsv', 'valid.tsv'):
        target = directory / name
        if not target.exists():
            shutil.copyfile(OLD / 'mirror' / name, target)
    indexes = directory / 'indexes'; indexes.mkdir(exist_ok=True)
    for source in (OLD / 'mirror/indexes').glob('*.json'):
        if not (indexes / source.name).exists():
            shutil.copyfile(source, indexes / source.name)
    receipt_path = directory / 'audio-receipts.json'
    receipt = json.loads(receipt_path.read_text(encoding='utf-8')) if receipt_path.exists() else {
        'schema': 1, 'pin': fetch_muljam_archive.PIN, 'selection_sha256': sha256(output / 'selection.json'), 'songs': {}}
    if receipt['selection_sha256'] != sha256(output / 'selection.json'):
        raise ValueError('Immutable selection changed')
    for song in plan['songs']:
        identity = song['id']
        if identity in receipt['songs'] or identity not in old_receipts['songs']:
            continue
        old_receipt = old_receipts['songs'][identity]
        target = output / 'audio' / identity; target.mkdir(parents=True, exist_ok=True)
        for name, key in (('audio.opus', 'opus_sha256'), ('audio.wav', 'wav_sha256')):
            source = OLD / 'audio' / identity / name
            if sha256(source) != old_receipt[key]:
                raise ValueError('Historical audio checksum mismatch')
            if not (target / name).exists():
                # A hard link saves space; all pilot audio is immutable.
                os.link(source, target / name)
        (target / 'lyrics.txt').write_text(song['lyrics'], encoding='utf-8', newline='\n')
        receipt['songs'][identity] = {**old_receipt, 'reused_from': str(OLD.relative_to(ROOT))}
        atomic_json(receipt_path, receipt)
    # Existing exact-Range/member-checking fetcher has per-operation bounds of
    # 512 MiB audio and 128 MiB headers. These fit this pilot; they are not old
    # work-period spending/storage caps. Preserve its source for reproducibility.
    shutil.copyfile(NUS / 'fetch_muljam_archive.py', output / 'fetch-source.py')
    sys.argv = ['fetch_muljam_archive.py', '--cohort', str(output), '--deadline', str(deadline)]
    fetch_muljam_archive.main()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'results/pilot-v1')
    parser.add_argument('--deadline', type=float, required=True)
    parser.add_argument('--acquire', action='store_true')
    args = parser.parse_args()
    if args.acquire:
        acquire(args.output.resolve(), args.deadline)
    else:
        plan = freeze(args.output.resolve(), args.deadline)
        print(json.dumps({key: plan[key] for key in ('counts', 'untouched_test_artists', 'audio_seconds', 'estimated_all_audio_and_initial_outputs_bytes')}), flush=True)
