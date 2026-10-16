"""Pinned MulJam inventory with license and artist exclusions, no model fitting.

Human test CSVs supply file identities ONLY for exclusion. Their timestamps and
text never enter the inventory, selection or fitting. Existing reference files
are never opened. Downloaded metadata and weak lyrics stay in ignored results.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
from time import time
import unicodedata
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LYRIC_PIN = '0b66527ed2f7ade13944b43364de403f8d99e638'
MTG_PIN = 'cafd8e20c265ed84f1e61f1c875327971f43a62f'
SOURCES = {
    **{f'{split}.meta': f'https://raw.githubusercontent.com/zhuole1025/LyricWhiz/{LYRIC_PIN}/MulJam_v2.0/preconstructed-split/{split}.meta'
       for split in ('train', 'valid', 'test')},
    **{Path(path).name: f'https://raw.githubusercontent.com/MTG/mtg-jamendo-dataset/{MTG_PIN}/{path}'
       for path in ('data/raw.tsv', 'data/raw.meta.tsv', 'audio_licenses.txt')},
}
MAX_METADATA_BYTES = 48 * 1024**2


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized(value):
    return ''.join(c for c in unicodedata.normalize('NFKD', value).casefold() if c.isalnum())


def track_id(value):
    found = re.search(r'(?:track_|/track/)?(\d+)(?:\.low)?(?:\.mp3)?$', value.rstrip('/').split('/')[-1])
    if not found:
        raise ValueError(f'Unrecognized track identity: {value}')
    return int(found.group(1))


def known_exclusions():
    """Use provenance metadata only; never inspect reference annotation paths."""
    identities, artists, sources = set(), set(), []
    paths = [ROOT/'experiments/streaming-alignment/configs/evaluation.json',
             ROOT/'experiments/cached-alignment/configs/fresh-selection.json',
             ROOT/'experiments/cached-alignment/configs/remaining-selection.json',
             ROOT/'experiments/lyrics-alignment/input/jamendo/sources.json']
    for path in paths:
        data = json.loads(path.read_text(encoding='utf-8'))
        for row in data.get('jobs', data.get('songs', data.get('samples', []))):
            provenance = row.get('source', row.get('provenance', ''))
            match = re.search(r'jamendo.com/track/(\d+)', provenance)
            if not match:
                raise ValueError(f'Missing Jamendo provenance in {path.name}')
            identities.add(int(match.group(1)))
            artist = row.get('artist') or row.get('title', '').split(' — ')[0] or row.get('songname', '').split(' - ')[0]
            artists.add(normalized(artist))
        sources.append({'path': str(path.relative_to(ROOT)), 'sha256': sha(path)})
    if len(identities) != 20 or not all(artists):
        raise ValueError('Expected all twenty inspected benchmark identities and artists')
    return identities, artists, sources


def download_metadata(directory, deadline):
    directory.mkdir(parents=True, exist_ok=True)
    received, receipts = 0, []
    for name, url in SOURCES.items():
        path = directory/name
        if path.exists():
            receipts.append({'file': name, 'url': url, 'bytes': path.stat().st_size, 'sha256': sha(path), 'reused': True})
            continue
        if time() >= deadline:
            raise TimeoutError('Work deadline expired')
        temporary = directory/(name+'.partial')
        if temporary.exists():
            raise FileExistsError(f'Preserve interrupted download before retry: {temporary}')
        count = 0
        with urlopen(Request(url, headers={'User-Agent': 'Spotifixer-local-research/1.0'}), timeout=45) as response, temporary.open('xb') as output:
            while chunk := response.read(128*1024):
                if time() >= deadline or received+len(chunk) > MAX_METADATA_BYTES:
                    raise TimeoutError('Metadata byte or work-time cap exceeded')
                output.write(chunk)
                count += len(chunk)
                received += len(chunk)
        temporary.rename(path)
        receipt = {'file': name, 'url': url, 'bytes': count, 'sha256': sha(path), 'reused': False}
        receipts.append(receipt)
        (directory/'downloads.json').write_text(json.dumps(receipts, indent=2)+'\n')
        print(json.dumps({'download': name, 'bytes': count}), flush=True)
    return receipts, received


def read_licenses(path):
    licenses = {}
    for block in path.read_text(encoding='utf-8').split('\n\n'):
        lines = block.strip().splitlines()
        if not lines:
            continue
        match = re.search(r'https?://creativecommons.org/licenses/([a-z-]+)/([\d.]+)/?', block)
        if match:
            licenses[track_id(lines[0])] = {'code': match.group(1), 'version': match.group(2), 'url': match.group(0), 'attribution': '\n'.join(lines[1:])}
    return licenses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE/'results/muljam-inventory-v1')
    parser.add_argument('--deadline', type=float, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output/'inventory.json').exists():
        raise FileExistsError('Inventory is frozen; use a new output directory')
    if shutil.disk_usage(output).free < 3*1024**3:
        raise OSError('Less than 3 GiB free')
    receipts, received = download_metadata(output/'metadata', args.deadline)
    excluded, artist_names, exclusion_sources = known_exclusions()
    raw = {}
    with (output/'metadata/raw.tsv').open(encoding='utf-8', newline='') as source:
        for row in csv.DictReader(source, delimiter='\t'):
            raw[track_id(row['TRACK_ID'])] = row
    names = {}
    with (output/'metadata/raw.meta.tsv').open(encoding='utf-8', newline='') as source:
        for row in csv.DictReader(source, delimiter='\t'):
            names[track_id(row['TRACK_ID'])] = row
    licenses = read_licenses(output/'metadata/audio_licenses.txt')
    excluded_artists = {row['ARTIST_ID'] for identity, row in raw.items()
                        if identity in excluded or normalized(names.get(identity, {}).get('ARTIST_NAME', '')) in artist_names}
    test_ids = set()
    # Interpret ONLY the file column, never human labels, text, times or language.
    with (output/'metadata/test.meta').open(encoding='utf-8', newline='') as source:
        for row in csv.DictReader(source):
            test_ids.add(track_id(row['file']))
    test_artists = {raw[identity]['ARTIST_ID'] for identity in test_ids if identity in raw}
    split_songs = {}
    for split in ('train', 'valid'):
        songs = defaultdict(list)
        with (output/f'metadata/{split}.meta').open(encoding='utf-8', newline='') as source:
            for row in csv.DictReader(source):
                if row['lang'] == 'en':
                    songs[track_id(row['file'])].append(row)
        split_songs[split] = songs
    valid_artists = {raw[identity]['ARTIST_ID'] for identity in split_songs['valid'] if identity in raw}
    counts, candidates = {}, []
    allowed = {'by', 'by-sa', 'by-nc', 'by-nc-sa'}
    for split, songs in split_songs.items():
        reasons = Counter()
        for identity, rows in songs.items():
            if identity not in raw or identity not in names:
                reasons['missing_identity_metadata'] += 1
                continue
            meta, name = raw[identity], names[identity]
            artist = meta['ARTIST_ID']
            reason = None
            if identity in excluded or artist in excluded_artists or normalized(name['ARTIST_NAME']) in artist_names:
                reason = 'prior_benchmark_artist'
            elif identity in test_ids or artist in test_artists:
                reason = 'human_test_artist'
            elif split == 'train' and artist in valid_artists:
                reason = 'weak_validation_artist'
            elif identity not in licenses or licenses[identity]['code'] not in allowed:
                reason = 'missing_or_no_derivatives_license'
            duration = float(meta['DURATION'])
            intervals = [(float(row['start']), float(row['end'])) for row in rows]
            if not reason and not 120 <= duration <= 480:
                reason = 'duration_outside_120_480'
            if not reason and (len(rows) < 12 or any(not math.isfinite(a+b) or a < 0 or b <= a or b > duration+2 for a,b in intervals)):
                reason = 'invalid_weak_boundaries_or_too_few_lines'
            if not reason and any(intervals[i][0] < intervals[i-1][0] for i in range(1, len(intervals))):
                reason = 'nonmonotonic_weak_starts'
            if not reason and any(not row['wrd'].strip() for row in rows):
                reason = 'empty_weak_line'
            if reason:
                reasons[reason] += 1
                continue
            path = rows[0]['file']
            if any(row['file'] != path for row in rows) or not re.fullmatch(r'\d+/\d+\.low\.mp3', path):
                raise ValueError('Unexpected or inconsistent audio path')
            candidates.append({'split': split, 'track_id': identity, 'artist_id': artist,
                               'artist': name['ARTIST_NAME'], 'title': name['TRACK_NAME'],
                               'duration': duration, 'file': path,
                               'audio_url': 'https://cdn.freesound.org/mtg-jamendo/raw_30s/audio-low/'+path,
                               'license': licenses[identity], 'weak_lines': rows})
            reasons['eligible'] += 1
        counts[split] = {'english_songs': len(songs), 'reasons': dict(reasons),
                         'eligible_artists': len({row['artist_id'] for row in candidates if row['split'] == split})}
    artist_sets = {split: {row['artist_id'] for row in candidates if row['split'] == split} for split in split_songs}
    assert not artist_sets['train'] & artist_sets['valid']
    assert not (artist_sets['train'] | artist_sets['valid']) & (test_artists | excluded_artists)
    inventory = {'schema': 1, 'created_epoch': time(), 'deadline_epoch': args.deadline,
                 'metadata': receipts, 'downloaded_bytes_this_run': received,
                 'exclusion_sources': exclusion_sources, 'excluded_prior_track_ids': sorted(excluded),
                 'excluded_prior_artist_ids': sorted(excluded_artists),
                 'human_test_identity_count': len(test_ids), 'human_test_artist_count': len(test_artists),
                 'test_labels_used': False, 'prior_reference_files_opened': False,
                 'training_supervision': 'MulJam model-generated weak line text and timestamps only',
                 'train_validation_test_artist_disjoint': True, 'counts': counts,
                 'candidates': sorted(candidates, key=lambda row: (row['split'], int(row['artist_id'].split('_')[-1]), row['track_id']))}
    (output/'inventory.json').write_text(json.dumps(inventory, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    shutil.copyfile(__file__, output/'inventory_source.py')
    print(json.dumps({key: inventory[key] for key in ('downloaded_bytes_this_run', 'human_test_identity_count', 'human_test_artist_count', 'counts')}), flush=True)


if __name__ == '__main__':
    main()
