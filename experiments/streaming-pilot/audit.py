"""Verify immutable audio/splits and prepare listening review, never test labels."""
import argparse
from collections import defaultdict, Counter
import json
import math
from pathlib import Path
import re
import shutil
import sys
import wave

import numpy as np
from data import HERE, ROOT, NUS, OLD, rank, atomic_json, sha256
sys.path.insert(0, str(ROOT))
from local_sync.convert import model_tokens


def check_splits(plan, heldout):
    groups = defaultdict(set)
    names = defaultdict(set)
    ids = set()
    from inventory_muljam import normalized
    for row in plan['songs'] + [{**row, 'split': 'test'} for row in heldout['songs']]:
        if row['id'] in ids:
            raise ValueError('Duplicate recording identity')
        ids.add(row['id']); groups[row['split']].add(row['artist_id'])
        names[row['split']].add(normalized(row['artist']))
    for first, second in [('train', 'valid'), ('train', 'test'), ('valid', 'test')]:
        if groups[first] & groups[second] or names[first] & names[second]:
            raise ValueError('Artist leakage')
    if len(ids) != 239 or len(groups['train']) != 200 or len(groups['valid']) != 20 or len(groups['test']) != 19:
        raise ValueError('Frozen artist counts changed')
    if not set(plan['scaling_subsets']['50']) < set(plan['scaling_subsets']['200']):
        raise ValueError('Data scaling subsets must be nested')
    return {split: len(artists) for split, artists in groups.items()}


def teacher_lines(plan):
    """Map exact old teacher words to supplied lines; no quality claim."""
    teachers = {}
    manifest_path = NUS / 'results/muljam-dense-teacher-v1/manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    old_plan = json.loads((OLD / 'selection.json').read_text(encoding='utf-8'))
    old_songs = {row['id']: row for row in old_plan['songs']}
    for batch in manifest['batches'].values():
        directory = manifest_path.parent / batch['directory']
        run = json.loads((directory / 'run.json').read_text(encoding='utf-8'))
        if sha256(directory / 'ctm') != run['ctm_sha256']:
            raise ValueError('Historical CTM checksum changed')
        rows = defaultdict(list)
        for line in (directory / 'ctm').read_text(encoding='utf-8').splitlines():
            identity, channel, start, length, word = line.split()
            rows[identity].append({'start': float(start), 'end': float(start)+float(length), 'word': word})
        for identity, words in rows.items():
            offset, converted = 0, []
            for line in old_songs[identity]['lyrics'].splitlines():
                tokens = model_tokens(line)[0]
                part = words[offset:offset+len(tokens)]
                if len(part) != len(tokens) or not part:
                    raise ValueError('Teacher line word count mismatch')
                if any(row['word'] != token and row['word'] not in ('<UNK>', 'BREATH*') for token, row in zip(tokens, part)):
                    raise ValueError('Teacher token mismatch')
                converted.append({'start': part[0]['start'], 'end': part[-1]['end'],
                                  'unknown': any(row['word'] in ('<UNK>', 'BREATH*') for row in part)})
                offset += len(tokens)
            if offset != len(words):
                raise ValueError('Teacher has additional words')
            teachers[identity] = converted
    return teachers


def inspect(cohort, output):
    if output.exists():
        raise FileExistsError('Audit outputs are immutable; use a fresh directory')
    output.mkdir(parents=True)
    plan = json.loads((cohort / 'selection.json').read_text(encoding='utf-8'))
    heldout = json.loads((cohort / 'heldout-identities.json').read_text(encoding='utf-8'))
    receipts = json.loads((cohort / 'mirror/audio-receipts.json').read_text(encoding='utf-8'))
    if receipts['status'] != 'complete' or receipts['selection_sha256'] != sha256(cohort / 'selection.json'):
        raise ValueError('Complete immutable acquisition required')
    splits = check_splits(plan, heldout)
    teachers = teacher_lines(plan)
    songs, flags, payloads = [], Counter(), {}
    mirror = {}
    for file in ('train.tsv', 'valid.tsv'):
        import csv
        with (cohort / 'mirror' / file).open(encoding='utf-8', newline='') as source:
            mirror.update({int(row['id']): row for row in csv.DictReader(source, delimiter='\t')})
    for row in plan['songs']:
        identity = row['id']; directory = cohort / 'audio' / identity
        receipt = receipts['songs'][identity]
        meta = mirror[row['track_id']]
        if (receipt['track_id'] != row['track_id'] or receipt['name'] != f'{row["track_id"]}.opus'
                or int(meta['artist_id']) != int(row['artist_id'].split('_')[-1])
                or abs(float(meta['durationInSec'])-row['duration']) > .2):
            raise ValueError('Archive/source/mirror recording identity differs')
        if sha256(directory / 'audio.opus') != receipt['opus_sha256'] or sha256(directory / 'audio.wav') != receipt['wav_sha256']:
            raise ValueError('Audio payload changed')
        if sha256(directory / 'lyrics.txt') != row['lyrics_sha256']:
            raise ValueError('Plain lyrics changed')
        if receipt['opus_sha256'] in payloads:
            raise ValueError('Exact duplicate audio across identities')
        payloads[receipt['opus_sha256']] = identity
        with wave.open(str(directory / 'audio.wav')) as handle:
            if (handle.getframerate(), handle.getnchannels(), handle.getsampwidth()) != (16000, 1, 2):
                raise ValueError('Unexpected decoded format')
            frames = handle.getnframes(); duration = frames/16000
            if abs(duration-row['duration']) > 2:
                raise ValueError('Recording duration differs from pinned metadata')
            pcm = np.frombuffer(handle.readframes(frames), dtype='<i2').astype(np.float32)/32768
        lines = []
        for index, weak in enumerate(row['weak_lines']):
            if not all(math.isfinite(weak[key]) for key in ('start', 'end')) or not 0 <= weak['start'] < weak['end'] <= duration+2:
                raise ValueError('Invalid weak interval')
            issues = []
            if index and weak['start'] < row['weak_lines'][index-1]['end']:
                issues.append('weak_line_overlap')
            if weak['end']-weak['start'] > 15:
                issues.append('long_line_or_gap_in_label')
            teacher = teachers.get(identity)
            other = teacher[index] if teacher and len(teacher) == len(row['weak_lines']) else None
            if other:
                if abs(other['start']-weak['start']) > .75:
                    issues.append('teacher_start_disagreement')
                if abs(other['end']-weak['end']) > .75:
                    issues.append('teacher_end_disagreement')
                if other['unknown']:
                    issues.append('teacher_unknown_word')
            flags.update(issues)
            lines.append({**weak, 'index': index, 'teacher': other, 'flags': issues})
        # Waveform is a listening aid, not a singing detector or manual label.
        width = 1600
        peaks = [float(np.max(np.abs(block))) if len(block) else 0 for block in np.array_split(pcm, width)]
        songs.append({**{key: row[key] for key in ('id', 'artist', 'title', 'split', 'license')},
                      'audio': '/audio/'+identity+'/audio.wav', 'duration': duration,
                      'wav_sha256': receipt['wav_sha256'], 'lyrics_sha256': row['lyrics_sha256'],
                      'metadata_duration_difference_seconds': duration-row['duration'],
                      'peaks': peaks, 'lines': lines})
    # Fixed random examples plus worst discrepancies. Never expose held-out audio.
    subset = []
    for split in ('train', 'valid'):
        choices = sorted((row for row in songs if row['split'] == split and any(line['teacher'] for line in row['lines'])), key=lambda row: rank(row['id']))
        random_songs = choices[:2]
        worst = sorted(choices, key=lambda row: sum(len(line['flags']) for line in row['lines']), reverse=True)[:1]
        for row in random_songs+worst:
            if row not in subset:
                subset.append(row)
    atomic_json(output / 'audit.json', {'schema': 1, 'selection_sha256': sha256(cohort / 'selection.json'),
                'status': 'LISTENING_REVIEW_REQUIRED', 'songs': subset})
    # Use hard links, never mutate audio. The static server exposes only audit files.
    import os
    for row in subset:
        target = output / 'audio' / row['id']; target.mkdir(parents=True)
        os.link(cohort / 'audio' / row['id'] / 'audio.wav', target / 'audio.wav')
    shutil.copyfile(HERE / 'audit.html', output / 'index.html')
    summary = {'schema': 1, 'passed_identity_and_split_contracts': True,
               'selection_sha256': sha256(cohort / 'selection.json'), 'audio_receipts_sha256': sha256(cohort / 'mirror/audio-receipts.json'),
               'source_sha256': sha256(__file__), 'artists': splits, 'verified_audio_and_lyrics': len(songs),
               'duplicate_audio_payloads': 0, 'test_labels_or_audio_used': False,
               'teacher_comparison_songs': len(teachers), 'flag_counts': dict(flags),
               'listening_review_songs': [row['id'] for row in subset],
               'human_listening_audits_completed': 0,
               'limitation': 'Identity/hash checks and teacher agreement do not prove recording edition, lyric correctness or sung boundaries. Waveform is not a vocal detector.'}
    atomic_json(output / 'identity-audit.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', type=Path, default=HERE / 'results/pilot-v1')
    parser.add_argument('--output', type=Path, default=HERE / 'results/audit-v1')
    args = parser.parse_args()
    inspect(args.cohort.resolve(), args.output.resolve())
