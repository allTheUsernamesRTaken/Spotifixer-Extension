"""Bounded scratch audio/text presence pilot on original human MUSDB sections.

Different architecture/objective from the phone/onset family, not a one-factor
comparison. No model labels, outside weights, held-out test payloads or invented
phone times. Canonical text contexts remain linguistic conversions of words.
"""
import argparse
import json
import math
import os
from pathlib import Path
import random
import shutil
from time import perf_counter, time
import numpy as np
import torch
from torch.nn import functional as F
from contrastive_model import ContrastiveAligner, contexts, section_contrastive
from data import HERE, atomic_json, sha256
from model import RECEPTIVE, STRIDE
from musdb_corpus import MusdbCorpus
from phone_sequence_corpus import phone_rows, row_hash
from recovery import utc_now


def vocabulary(rows):
    by_song = {}
    for row in rows:
        by_song.setdefault(row['id'], set()).update(contexts(row['targets']))
    return sorted(set().union(*by_song.values())), by_song


def negatives(positive, song, global_vocabulary, rng, count=64):
    """Include same-recording wrong contexts to discourage timbre shortcuts."""
    excluded = set(positive)
    local = sorted(set(song) - excluded)
    chosen = rng.sample(local, min(count // 2, len(local)))
    pool = [q for q in global_vocabulary if q not in excluded and q not in chosen]
    chosen += rng.sample(pool, min(count - len(chosen), len(pool)))
    if not chosen:
        raise ValueError('No mismatched context queries; do not fabricate negatives')
    return chosen


def section_outputs(model, pcm, prefix, device):
    """Keep the source 20ms clock, dropping the frame crossing the crop border."""
    state = None
    primed = 0
    if len(prefix):
        with torch.no_grad():
            before, _, state = model.forward_chunk(torch.from_numpy(prefix)[None].to(device))
        primed = before.shape[1]
    audio, voice, _ = model.forward_chunk(torch.from_numpy(pcm)[None].to(device), state)
    dropped = len(prefix) // STRIDE - primed
    expected = (len(pcm) - RECEPTIVE) // STRIDE + 1
    if audio.shape[1] - dropped != expected:
        raise ValueError('Changed section/source frame clock')
    return audio[0, dropped:], voice[0, dropped:]


def example(model, corpus, row, global_vocabulary, by_song, rng, device):
    pcm, _, voice_target, known = corpus.example(row)
    start = max(0, row['left'] - model.audio_context_frames * STRIDE)
    prefix = corpus.audio(row['id'])[start:row['left']].copy()
    audio, voice = section_outputs(model, pcm, prefix, device)
    positive = sorted(set(contexts(row['targets'])))
    negative = negatives(positive, by_song[row['id']], global_vocabulary, rng)
    all_queries = positive + negative
    embeddings = model.encode_text(torch.tensor(all_queries, dtype=torch.long, device=device))
    matching, p, n = section_contrastive(audio, embeddings[:len(positive)], embeddings[len(positive):])
    mask = torch.tensor(known, device=device)
    targets = torch.tensor(voice_target, device=device)
    activity = F.binary_cross_entropy_with_logits(voice[mask], targets[mask]) if mask.any() else voice.sum() * 0
    loss = matching + .1 * activity
    detail = {'id': row['id'], 'line': row['line'], 'frames': len(audio),
              'positive_queries': len(positive), 'negative_queries': len(negative),
              'matching_loss': float(matching.detach()), 'weak_activity_loss': float(activity.detach())}
    return loss, detail, (audio, voice, targets, mask, positive, p, n)


def evaluate(model, corpus, rows, global_vocabulary, by_song, device):
    model.eval()
    values, positives, mismatches, aucs, hard_aucs = [], [], [], [], []
    sung_known = gap_known = false_gap = missed_sung = 0
    with torch.no_grad():
        for index, row in enumerate(rows):
            loss, _, state = example(model, corpus, row, global_vocabulary, by_song,
                                     random.Random(91411 + index), device)
            audio, voice, target, known, queries, p, n = state
            values.append(float(loss))
            positives.extend(p.cpu().tolist()); mismatches.extend(n.cpu().tolist())
            if len(p):
                aucs.append(float(((p[:, None] > n[None]) + .5 * (p[:, None] == n[None])).float().mean()))
                # Same central sound, different supplied context: explicitly a
                # stricter diagnostic than learning a categorical phone identity.
                present = set(queries)
                hard = [q for q in global_vocabulary if q not in present and any(q[2] == positive[2] for positive in queries)]
                hard = random.Random(771 + index).sample(hard, min(64, len(hard)))
                if hard:
                    scores = (audio @ model.encode_text(torch.tensor(hard, device=device)).T).amax(0)
                    comparisons = []
                    for i, query in enumerate(queries):
                        matching = [j for j, negative in enumerate(hard) if negative[2] == query[2]]
                        if matching:
                            other = scores[matching]
                            comparisons.append(float(((p[i] > other) + .5 * (p[i] == other)).float().mean()))
                    if comparisons:
                        hard_aucs.append(float(np.mean(comparisons)))
            sung = known & (target > .5); gaps = known & (target < .5)
            sung_known += int(sung.sum()); gap_known += int(gaps.sum())
            false_gap += int(((voice.sigmoid() >= .6) & gaps).sum())
            missed_sung += int(((voice.sigmoid() < .6) & sung).sum())
    return {'loss': float(np.mean(values)), 'positive_peak_mean': float(np.mean(positives)),
            'negative_peak_mean': float(np.mean(mismatches)), 'within_section_pair_auc': float(np.mean(aucs)),
            'same_center_context_auc': float(np.mean(hard_aucs)), 'positive_query_count': len(positives),
            'sections_with_hard_queries': len(hard_aucs), 'weak_sung_frames': sung_known, 'weak_gap_frames': gap_known,
            'weak_gap_voice_false_rate': false_gap / max(1, gap_known),
            'weak_sung_voice_miss_rate': missed_sung / max(1, sung_known)}


def runtime(model):
    """Cached CPU model throughput only; excludes tracker/browser/capture."""
    model = model.cpu().eval()
    generator = torch.Generator().manual_seed(9918)
    packet = torch.randn(1, 3840, generator=generator) * .03
    state = None; costs = []; frames = 0
    with torch.no_grad():
        for _ in range(80):
            tick = perf_counter(); audio, _, state = model.forward_chunk(packet, state)
            costs.append(perf_counter() - tick); frames += audio.shape[1]
    return {'packets': 80, 'packet_seconds': .24, 'frames': frames,
            'first_packet_seconds': costs[0], 'packet_p95_seconds': float(np.quantile(costs, .95)),
            'real_time_factor': sum(costs) / (80 * .24),
            'scope': 'synthetic PCM, cached causal CPU audio encoder only; no sleep/queue/tracker/query/browser benchmark'}


def fit(args):
    if time() >= args.deadline:
        raise TimeoutError('Work-period deadline')
    if shutil.disk_usage(args.output.parent).free < 5 * 1024**3:
        raise OSError('Preserve5GiB operating headroom')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    corpus = MusdbCorpus(args.corpus, args.review)
    train = json.loads(args.train_rows.read_text()); valid = json.loads(args.dev_rows.read_text())
    expected, _ = phone_rows(corpus.records['train'])
    if row_hash(train) != row_hash(expected):
        raise ValueError('Changed human-source training sections/pronunciations')
    if any(corpus.songs[row['id']]['split'] != split for split, rows in (('train', train), ('valid', valid)) for row in rows):
        raise ValueError('Crossed training/development split')
    expected_valid = { (r['id'], r['line']): r for r in phone_rows(corpus.records['valid'])[0] }
    if any(expected_valid.get((r['id'], r['line'])) != r for r in valid):
        raise ValueError('Changed human-source development section')
    global_vocabulary, train_song_queries = vocabulary(train)
    _, valid_song_queries = vocabulary(valid)
    # A fixed evenly spaced64 of the already frozen160section dev sample.
    validation = [valid[i] for i in np.linspace(0, len(valid) - 1, min(64, len(valid)), dtype=int)]
    names = ('contrastive_model.py', 'train_contrastive.py', 'musdb_corpus.py', 'phone_sequence_corpus.py',
             'phone_alignment.py', 'prepare_musdb.py', 'corpus.py', 'model.py', 'data.py')
    contract = {'architecture': 'causal_spectral_CNN_contextual_text_contrastive', 'initialization': 'scratch',
                'initialization_scope': 'all learned audio/text/activity weights fresh; fixed Hann/FFT/mel only; no external encoder or own phone continuation',
                'seed': args.seed, 'steps': args.steps, 'warmup': 50, 'lr': .001, 'microbatch': 4,
                'loss': 'section-positive context maximum cosine toward1, explicit wrong-context maximum toward0, plus.1original-stem weak activity BCE',
                'sampling': 'three uniformly sampled text sections plus one uniformly sampled author gap per update;32same-song and remaining global mismatched contexts, up to64total',
                'label_semantics': 'human-author words/coarse section intervals; canonical5phone contexts, no individual phone times or forced complete paths',
                'audio_receptive_seconds': 1.225, 'future_audio_seconds': 0,
                'input': 'original full mixtures only; received inference uses mixtures; no clean-vocal training or model teachers',
                'selection': 'minimum combined weak matching/activity loss on fixed64artist-held-out development sections, not highlighting acceptance',
                'manifest_sha256': sha256(args.corpus / 'manifest.json'), 'review_sha256': sha256(args.review),
                'train_rows_sha256': row_hash(train), 'validation_rows_sha256': row_hash(validation),
                'sources': {name: sha256(HERE / name) for name in names},
                'limits': 'new architecture/objective on existing small data, not a one-factor comparison; retrieval/loss not highlighting quality; test untouched'}
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / 'run.json'; latest = args.output / 'latest.pt'
    device = 'cpu' if args.preflight else 'cuda'
    model = ContrastiveAligner(args.seed)
    parameters = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    rng = random.Random(args.seed)
    step = 0; elapsed = 0.; best = float('inf')
    if path.exists():
        run = json.loads(path.read_text())
        if run['contract'] != contract or run['status'] == 'complete':
            raise ValueError('Preserve completed/changed training run')
        saved = torch.load(latest, map_location='cpu', weights_only=False)
        if saved['contract'] != contract:
            raise ValueError('Changed saved model contract')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        rng.setstate(saved['rng']); torch.set_rng_state(saved['torch_rng'])
        torch.cuda.set_rng_state(saved['cuda_rng'])
        step, elapsed, best = saved['step'], saved['elapsed'], saved['best']
        run['history'] = [row for row in run['history'] if row['step'] <= step]
        run['draws'] = [row for row in run['draws'] if row['step'] <= step]
    else:
        source = args.output / 'source'; source.mkdir()
        for name in names: shutil.copyfile(HERE / name, source / name)
        atomic_json(args.output / 'train-rows.json', train)
        atomic_json(args.output / 'dev-rows.json', validation)
        run = {'schema': 1, 'status': 'preparing', 'started_at': utc_now(), 'contract': contract,
               'parameters': parameters, 'train_songs': len(train_song_queries), 'train_sections': len(train),
               'unique_train_contexts': len(global_vocabulary), 'history': [], 'draws': [],
               'runtime': runtime(model)}
    model.to(device)
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor): state[key] = value.to(device)
    text = [r for r in train if r['targets']]; gaps = [r for r in train if not r['targets']]
    started = perf_counter()

    def update():
        model.train(); optimizer.zero_grad(set_to_none=True)
        details = []
        for pool in (text, text, text, gaps):
            row = rng.choice(pool)
            value, detail, _ = example(model, corpus, row, global_vocabulary, train_song_queries, rng, device)
            (value / 4).backward(); details.append(detail)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        if not torch.isfinite(norm): raise ValueError('Nonfinite contrastive gradient')
        optimizer.step()
        return details, float(norm)

    def save(destination):
        temporary = destination.with_suffix('.tmp')
        torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'contract': contract,
                    'step': step, 'best': best, 'elapsed': elapsed + perf_counter() - started,
                    'rng': rng.getstate(), 'torch_rng': torch.get_rng_state(),
                    'cuda_rng': torch.cuda.get_rng_state() if device == 'cuda' else None}, temporary)
        temporary.replace(destination)

    if args.preflight:
        details, norm = update()
        run.update(status='complete', mode='CPU4example_gradient_preflight_ONLY', examples=details,
                   gradient_norm=norm, elapsed_seconds=perf_counter() - started)
        atomic_json(path, run)
        print(json.dumps({key: run[key] for key in ('status', 'mode', 'parameters', 'runtime', 'gradient_norm', 'elapsed_seconds')}), flush=True)
        return
    torch.cuda.reset_peak_memory_stats()
    if step == 0:
        score = evaluate(model, corpus, validation, global_vocabulary, valid_song_queries, device)
        best = score['loss']; run['history'].append({'step': 0, 'validation': score})
        save(args.output / 'best.pt'); save(latest)
    for key in ('finished_at', 'stop_reason', 'latest_sha256'): run.pop(key, None)
    run.update(status='running', pid=os.getpid()); atomic_json(path, run)
    while step < args.steps:
        reason = ('review' if step >= args.stop_after else 'deadline' if time() >= args.deadline else
                  'time' if elapsed + perf_counter() - started >= args.max_seconds else
                  'storage' if shutil.disk_usage(args.output).free < 5 * 1024**3 else
                  'request' if (args.output / 'stop-request.json').exists() else None)
        if reason:
            run.update(status='checkpointed_budget_stop', stop_reason=reason); break
        learning_rate = .001 * min(1., (step + 1) / 50) * (.1 + .9 * .5 * (1 + math.cos(math.pi * min(1., step / args.steps))))
        for group in optimizer.param_groups: group['lr'] = learning_rate
        details, norm = update(); step += 1
        run['draws'].append({'step': step, 'examples': details})
        if step % 100 == 0 or step == args.steps:
            score = evaluate(model, corpus, validation, global_vocabulary, valid_song_queries, device)
            item = {'step': step, 'validation': score, 'gradient_norm': norm,
                    'elapsed_seconds': elapsed + perf_counter() - started}
            run['history'].append(item)
            if score['loss'] < best: best = score['loss']; save(args.output / 'best.pt')
            save(latest); atomic_json(path, run)
            print(json.dumps(item), flush=True)
    save(latest)
    run.update(status='complete' if step == args.steps else run['status'], step=step,
               finished_at=utc_now(), elapsed_seconds=elapsed + perf_counter() - started,
               peak_gpu_bytes=torch.cuda.max_memory_allocated(), latest_sha256=sha256(latest))
    atomic_json(path, run)
    print(json.dumps({key: run[key] for key in ('status', 'step', 'elapsed_seconds', 'peak_gpu_bytes')}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus', 'review', 'train-rows', 'dev-rows', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--deadline', type=float, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--stop-after', type=int, default=500)
    parser.add_argument('--max-seconds', type=int, default=2400)
    parser.add_argument('--preflight', action='store_true')
    fit(parser.parse_args())
