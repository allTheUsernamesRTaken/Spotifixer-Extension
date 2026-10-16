"""Freeze and fetch an artist-disjoint weakly labeled English singing cohort.

Selection depends on pinned metadata and cached CMU pronunciations only. Never
reads benchmark references or human test text/times. No outcome-based replacement.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import time
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent/'streaming-alignment'))
from local_sync.convert import model_tokens
from local_sync.resources import ffmpeg
from recovery import atomic_json, sha256
from inventory_muljam import normalized

MAX_AUDIO_BYTES = 256*1024**2
MAX_OUTPUT_BYTES = 2*1024**3
SEED = 'spotifixer-muljam-cohort-v1-seed0'


def rank(value):
    return hashlib.sha256((SEED+str(value)).encode()).hexdigest()


def freeze(inventory_path, output, deadline):
    import nltk
    cmu = nltk.corpus.cmudict.dict()  # Cached only; no implicit downloads.
    classes = sorted({re.sub(r'\d', '', phone) for pronunciations in cmu.values() for pron in pronunciations for phone in pron})
    if len(classes) != 39:
        raise ValueError('Expected cached 39-phone English CMU inventory')
    dictionary_hash = hashlib.sha256(json.dumps(cmu, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    inventory = json.loads(inventory_path.read_text(encoding='utf-8'))
    if not inventory['train_validation_test_artist_disjoint'] or inventory['test_labels_used']:
        raise ValueError('Unacceptable inventory supervision')
    metadata_dir = inventory_path.parent/'metadata'
    for receipt in inventory['metadata']:
        if sha256(metadata_dir/receipt['file']) != receipt['sha256']:
            raise ValueError('Pinned metadata has changed')
    reasons, eligible = Counter(), []
    for candidate in inventory['candidates']:
        rows, crops, total, known = candidate['weak_lines'], [], 0, 0
        for index, row in enumerate(rows):
            words = model_tokens(row['wrd'])[0]
            total += len(words)
            known += sum(word.lower() in cmu for word in words)
            start, end = float(row['start']), float(row['end'])
            previous_end = float(rows[index-1]['end']) if index else 0
            next_start = float(rows[index+1]['start']) if index+1 < len(rows) else candidate['duration']
            if (not words or any(word.lower() not in cmu for word in words)
                    or not 1.5 <= end-start <= 12 or start < previous_end-.2 or end > next_start+.2):
                continue
            phones = [re.sub(r'\d', '', phone) for word in words for phone in cmu[word.lower()][0]]
            left, right = max(0, start-.15, min(start, previous_end)), min(candidate['duration'], end+.15, max(end, next_start))
            if len(phones) < 3 or (right-left)/.03 < 2*len(phones):
                continue
            crops.append({'line': index, 'start': left, 'end': right, 'weak_start': start, 'weak_end': end,
                          'words': words, 'phones': phones})
        if total == 0 or known/total < .95 or len(crops) < 12:
            reasons['insufficient_pronounced_weak_lines'] += 1
            continue
        text = '\n'.join(' '.join(model_tokens(row['wrd'])[0]) for row in rows)
        eligible.append({**{key: candidate[key] for key in ('split','track_id','artist_id','artist','title','duration','file','audio_url','license')},
                         'normalized_artist': normalized(candidate['artist']), 'lyrics': text,
                         'lyrics_sha256': hashlib.sha256(text.encode()).hexdigest(),
                         'pronounced_word_fraction': known/total, 'crops': crops})
    selected, blocked_names, blocked_text = [], set(), set()
    # Validation first ensures name aliases and duplicate transcripts stay out of
    # training in addition to the inventory's strict MTG artist-ID exclusion.
    for split, maximum, minimum in [('valid', 10, 8), ('train', 64, 64)]:
        artists = {}
        for row in eligible:
            if row['split'] == split:
                artists.setdefault(row['artist_id'], []).append(row)
        count = 0
        for artist in sorted(artists, key=rank):
            choices = sorted(artists[artist], key=lambda row: rank(row['track_id']))
            choices = [row for row in choices if row['normalized_artist'] not in blocked_names and row['lyrics_sha256'] not in blocked_text]
            if not choices:
                continue
            row = choices[0]
            row['id'] = f'mj{row["track_id"]}'
            selected.append(row)
            blocked_names.add(row['normalized_artist'])
            blocked_text.add(row['lyrics_sha256'])
            count += 1
            if count == maximum:
                break
        if count < minimum:
            raise ValueError(f'Insufficient fixed eligible {split} artists: {count}')
    if len({row['artist_id'] for row in selected}) != len(selected):
        raise ValueError('Artist collision')
    plan = {'schema': 1, 'created_epoch': time(), 'deadline_epoch': deadline,
            'inventory_sha256': sha256(inventory_path), 'cached_cmudict_sha256': dictionary_hash,
            'seed': SEED, 'classes': ['BLANK']+classes,
            'selection': 'Validation first; SHA256 seeded artist order, SHA256 seeded track order; one track per artist; no outcome-based replacements',
            'supervision': 'MulJam model-generated line intervals and text only; cached CMU first pronunciation; no human references',
            'eligibility': 'CC BY/BY-SA/BY-NC/BY-NC-SA; 120-480s; >=95% CMU words; >=12 usable 1.5-12s nonoverlapping lines with >=2 CTC frames per phone; <=.15s context padding',
            'download_cap_bytes': MAX_AUDIO_BYTES, 'new_output_cap_bytes': MAX_OUTPUT_BYTES,
            'counts': dict(Counter(row['split'] for row in selected)), 'selection_rejections': dict(reasons),
            'total_audio_seconds': sum(row['duration'] for row in selected),
            'weak_training_seconds': sum(crop['end']-crop['start'] for row in selected if row['split']=='train' for crop in row['crops']),
            'source_sha256': sha256(__file__), 'songs': selected}
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output/'selection.json', plan)
    shutil.copyfile(__file__, output/'prepare_source.py')
    return plan


def download(plan, output, deadline):
    state_path = output/'downloads.json'
    state = json.loads(state_path.read_text()) if state_path.exists() else {'schema': 1, 'network_bytes': 0, 'songs': {}}
    if sha256(output/'selection.json') != state.get('selection_sha256', sha256(output/'selection.json')):
        raise ValueError('Selection changed after download started')
    state['selection_sha256'] = sha256(output/'selection.json')
    for row in plan['songs']:
        directory = output/'audio'/row['id']
        directory.mkdir(parents=True, exist_ok=True)
        mp3, wav = directory/'audio.mp3', directory/'audio.wav'
        previous = state['songs'].get(row['id'])
        if previous and mp3.exists() and sha256(mp3) == previous.get('mp3_sha256'):
            if wav.exists() and sha256(wav) == previous.get('wav_sha256'):
                continue
        elif mp3.exists():
            raise FileExistsError('Unreceipted existing MP3; preserve it before retry')
        if not mp3.exists():
            if time() >= deadline or shutil.disk_usage(output).free < 3*1024**3:
                raise TimeoutError('Deadline or free-space guard')
            temporary = directory/f'audio-{time():.6f}.partial'
            try:
                with urlopen(Request(row['audio_url'], headers={'User-Agent':'Spotifixer-local-research/1.0'}), timeout=45) as response, temporary.open('xb') as target:
                    if int(response.headers.get('Content-Length', 0)) > 12*1024**2:
                        raise ValueError('Track exceeds 12 MiB download bound')
                    count = 0
                    while chunk := response.read(128*1024):
                        # Count every received byte, including interrupted downloads.
                        count += len(chunk)
                        state['network_bytes'] += len(chunk)
                        atomic_json(state_path, state)
                        if count > 12*1024**2 or state['network_bytes'] > MAX_AUDIO_BYTES or time() >= deadline:
                            raise TimeoutError('Audio byte or deadline cap')
                        target.write(chunk)
                temporary.rename(mp3)
            except Exception as error:
                state['failure'] = {'id': row['id'], 'error': f'{type(error).__name__}: {error}', 'partial': str(temporary)}
                atomic_json(state_path, state)
                raise
            state['songs'][row['id']] = {'bytes': mp3.stat().st_size, 'mp3_sha256': sha256(mp3)}
            atomic_json(state_path, state)
        if wav.exists():
            raise FileExistsError('Unverified prepared WAV; preserve it before retry')
        subprocess.run([ffmpeg(), '-hide_banner', '-loglevel', 'error', '-i', str(mp3), '-ar', '16000', '-ac', '1', str(wav)],
                       check=True, timeout=max(1, min(90, int(deadline-time()))))
        import wave
        with wave.open(str(wav), 'rb') as handle:
            duration = handle.getnframes()/handle.getframerate()
            if abs(duration-row['duration']) > 2 or handle.getsampwidth() != 2:
                raise ValueError('Prepared audio differs from pinned duration/format')
        state['songs'][row['id']].update(wav_sha256=sha256(wav), wav_bytes=wav.stat().st_size, decoded_duration=duration)
        (directory/'lyrics.txt').write_text(row['lyrics'], encoding='utf-8', newline='\n')
        atomic_json(directory/'attribution.json', {key: row[key] for key in ('track_id','artist','title','audio_url','license')})
        atomic_json(state_path, state)
        print(json.dumps({'downloaded_song':row['id'], 'split':row['split'], 'completed':len(state['songs']), 'network_bytes':state['network_bytes']}), flush=True)
    state['status'] = 'complete'
    state.pop('failure', None)
    atomic_json(state_path, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path, default=HERE/'results/muljam-inventory-v1/inventory.json')
    parser.add_argument('--output', type=Path, default=HERE/'results/muljam-cohort-v1')
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--deadline', type=float, required=True)
    args = parser.parse_args()
    if time() >= args.deadline:
        raise TimeoutError('Work deadline expired')
    selection = args.output/'selection.json'
    plan = json.loads(selection.read_text()) if selection.exists() else freeze(args.inventory.resolve(), args.output.resolve(), args.deadline)
    print(json.dumps({key: plan[key] for key in ('counts','total_audio_seconds','weak_training_seconds','download_cap_bytes')}), flush=True)
    if args.download:
        download(plan, args.output.resolve(), args.deadline)


if __name__ == '__main__':
    main()
