"""Inspect a pinned public MTG audio mirror without downloading archive bodies."""
import csv
import io
import json
from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
PIN = '8265518f6b5127d386a85ab5c380d867ff9ae70b'
BASE = f'https://huggingface.co/datasets/rkstgr/mtg-jamendo/resolve/{PIN}/'


def main():
    from prepare_muljam import sha256, atomic_json
    output = HERE/'results/muljam-cohort-v1'
    songs = json.loads((output/'selection.json').read_text())['songs']
    wanted = {row['track_id']: row for row in songs}
    directory = output/'mirror'
    directory.mkdir(exist_ok=True)
    mappings, receipts = {}, []
    for split, file in [('train', 'train.tsv'), ('val', 'valid.tsv')]:
        path = directory/file
        if not path.exists():
            with urlopen(BASE+file, timeout=30) as response:
                data = response.read(16*1024**2+1)
            if len(data) > 16*1024**2:
                raise ValueError('Mirror metadata cap exceeded')
            path.write_bytes(data)
        receipts.append({'file': file, 'bytes': path.stat().st_size, 'sha256': sha256(path), 'url': BASE+file})
        for row in csv.DictReader(io.StringIO(path.read_text(encoding='utf-8')), delimiter='\t'):
            identity = int(row['id'])
            if identity in wanted:
                source = wanted[identity]
                if (int(row['artist_id']) != int(source['artist_id'].split('_')[-1])
                        or abs(float(row['durationInSec'])-source['duration']) > .2):
                    raise ValueError('Mirror source identity/duration differs')
                mappings[identity] = {'track_id': identity, 'split': split, 'chunk': int(row['chunk_nr'])}
    missing = sorted(wanted.keys()-mappings.keys())
    receipt = {'mirror_pin': PIN, 'metadata': receipts, 'missing_selected_tracks': missing,
               'matched_tracks': len(mappings), 'distinct_archives': len({(row['split'],row['chunk']) for row in mappings.values()}),
               'mapping': list(mappings.values())}
    atomic_json(directory/'inspection.json', receipt)
    if missing:
        raise ValueError(f'Fixed selected tracks missing from mirror: {missing}')
    first = mappings[songs[0]['track_id']]
    url = BASE+f'data/{first["split"]}/{first["chunk"]}.tar'
    with urlopen(Request(url, headers={'Range': 'bytes=0-511', 'Accept-Encoding':'identity'}), timeout=30) as response:
        header = response.read(513)
        probe = {'status': response.status, 'content_range': response.headers.get('Content-Range'), 'bytes': len(header)}
        if response.status != 206 or len(header) != 512:
            raise ValueError(f'Archive server did not honor the bounded range: {probe}')
    import tarfile
    info = tarfile.TarInfo.frombuf(header, 'utf-8', 'surrogateescape')
    receipt['range_probe'] = {**probe, 'first_member': info.name, 'first_size': info.size, 'archive': url}
    atomic_json(directory/'inspection.json', receipt)
    print(json.dumps({key:receipt[key] for key in ('matched_tracks','distinct_archives','missing_selected_tracks','range_probe')}), flush=True)


if __name__ == '__main__':
    main()
