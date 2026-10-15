"""Annotation-free completed-recording singing CTC comparison batch.

Only audio and supplied plain lyrics enter inference. Symmetric context and CTC
backtrace use a completed recording; this is never first-listen prediction.
"""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import shutil
import sys
import time
import wave
import numpy as np
from scipy.signal import resample_poly
from acoustic import HERE, ROOT
from backend import AcousticModel
from recovery import atomic_json, sha256, process_lock


def run(config, output, deadline, resume=False):
    import torch
    import torchaudio
    config = Path(config)
    jobs = json.loads(config.read_text())['jobs']
    if any('reference' in job for job in jobs):
        raise ValueError('Inference configuration must not contain references')
    if output.exists() and not resume:
        raise FileExistsError('Batch exists; preserved. Use --resume for completed songs.')
    output.mkdir(parents=True, exist_ok=True)
    source = output / 'source'
    if not source.exists():
        source.mkdir()
        for path in [Path(__file__), HERE / 'backend.py', HERE / 'acoustic.py']:
            shutil.copyfile(path, source / path.name)
        shutil.copyfile(config, output / 'config.json')
    elif sha256(output / 'config.json') != sha256(config):
        raise ValueError('Resume configuration differs')
    if deadline - time.time() < 60:
        raise TimeoutError('Insufficient time before deadline')
    torch.set_num_threads(4)
    torch.manual_seed(0)
    began = time.perf_counter()
    backend = AcousticModel('singing', separate=True)
    torch.cuda.synchronize()
    loaded = time.perf_counter() - began
    labels = {label: i for i, label in enumerate(backend.labels)}
    meta = {'status': 'running', 'started_at': datetime.now(timezone.utc).isoformat(),
        'pid': __import__('os').getpid(), 'mode': 'offline completed-recording singing CTC with symmetric Demucs',
        'reference_inputs': False, 'config_sha256': sha256(config), 'checkpoint_sha256': sha256(backend.checkpoint),
        'source_sha256': {p.name: sha256(p) for p in source.iterdir()},
        'shared_model_load_seconds': loaded, 'deadline_epoch': deadline,
        'torch': torch.__version__, 'torchaudio': torchaudio.__version__, 'gpu': torch.cuda.get_device_name(0),
        'songs': []}
    atomic_json(output / 'run.json', meta)
    for job in jobs:
        if deadline - time.time() < 60:
            meta['status'] = 'budget_checkpoint'
            break
        name = job['id']
        if not name.isalnum():
            raise ValueError('Alphanumeric song identity required')
        audio, lyrics = ROOT / job['audio'], ROOT / job['lyrics']
        out = output / name
        hashes = {'audio_sha256': sha256(audio), 'lyrics_sha256': sha256(lyrics)}
        if (out / 'run.json').exists():
            previous = json.loads((out / 'run.json').read_text())
            if previous['status'] != 'complete' or any(previous[k] != v for k, v in hashes.items()):
                raise ValueError('Incomplete or changed song exists; preserve and use a new output directory')
            if sha256(out / 'alignment.json') != previous['alignment_sha256']:
                raise ValueError('Saved alignment changed')
            meta['songs'].append(previous)
            continue
        out.mkdir(exist_ok=False)
        torch.cuda.reset_peak_memory_stats()
        tick = time.perf_counter()
        receipt = {'id': name, **hashes, 'status': 'running'}
        try:
            lines = [s.strip() for s in lyrics.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
            groups = [re.findall(r"[A-Za-z]+(?:['’][A-Za-z]+)*", line) for line in lines]
            if any(not group for group in groups):
                raise ValueError('Comparator has an unsupported empty lyric line')
            words = [word.replace('’', "'").upper() for group in groups for word in group]
            targets = [labels[c] for c in '|'.join(words)]
            with wave.open(str(audio), 'rb') as stream:
                rate, channels = stream.getframerate(), stream.getnchannels()
                if stream.getsampwidth() != 2:
                    raise ValueError('PCM16 input required')
                pcm = np.frombuffer(stream.readframes(stream.getnframes()), dtype='<i2')
                pcm = pcm.reshape(-1, channels).astype(np.float32).mean(1) / 32768
            divisor = math.gcd(rate, 16000)
            pcm = resample_poly(pcm, 16000 // divisor, rate // divisor).astype(np.float32)
            duration = len(pcm) / 16000
            frames = (len(pcm) - 400) // 320 + 1
            pieces = []
            for first in range(0, frames, 1000):
                if time.time() >= deadline:
                    raise TimeoutError('Work-period deadline')
                left = max(0, first - 100) * 320
                right = min(len(pcm), (first + 1100) * 320 + 400)
                logits = backend.infer(pcm[left:right])
                offset = first - left // 320
                pieces.append(logits[offset:offset + min(1000, frames - first)])
            emissions = np.concatenate(pieces)
            if len(emissions) != frames:
                raise ValueError('Acoustic grid changed')
            with torch.inference_mode():
                aligned, scores = torchaudio.functional.forced_align(torch.from_numpy(emissions)[None].cuda(),
                    torch.tensor([targets], dtype=torch.int32, device='cuda'), blank=0)
                spans = torchaudio.functional.merge_tokens(aligned[0], scores[0].exp(), blank=0)
            if [span.token for span in spans] != targets:
                raise ValueError('CTC omitted lyric characters')
            segments, offset = [], 0
            for line, group in zip(lines, groups):
                aligned_words = []
                for word in group:
                    selected = spans[offset:offset + len(word)]
                    aligned_words.append({'word': word, 'start': selected[0].start * .02 + .0125,
                        'end': min(duration, selected[-1].end * .02 + .0125)})
                    offset += len(word) + 1
                segments.append({'text': line, 'start': aligned_words[0]['start'],
                    'end': aligned_words[-1]['end'], 'words': aligned_words, 'enabled': True})
            atomic_json(out / 'alignment.json', {'segments': segments,
                'mode': 'completed-recording comparator; symmetric context; no reference inputs'})
            torch.cuda.synchronize()
            receipt.update(status='complete', duration_seconds=duration, line_count=len(lines),
                pipeline_seconds_excluding_shared_load=time.perf_counter() - tick,
                peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                alignment_sha256=sha256(out / 'alignment.json'))
        except Exception as error:
            receipt.update(status='failed', error=f'{type(error).__name__}: {error}',
                           pipeline_seconds_excluding_shared_load=time.perf_counter() - tick)
        atomic_json(out / 'run.json', receipt)
        meta['songs'].append(receipt)
        atomic_json(output / 'run.json', meta)
        print(json.dumps({k: receipt[k] for k in ['id', 'status', 'pipeline_seconds_excluding_shared_load']}), flush=True)
    else:
        meta['status'] = 'complete'
    meta.update(finished_at=datetime.now(timezone.utc).isoformat(),
        total_seconds=time.perf_counter() - began, failed_songs=sum(s['status'] != 'complete' for s in meta['songs']))
    atomic_json(output / 'run.json', meta)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['config', 'output']:
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--deadline', type=float, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    with process_lock(HERE.parent / 'streaming-alignment/results/gpu.lock'):
        run(args.config, args.output, args.deadline, args.resume)
