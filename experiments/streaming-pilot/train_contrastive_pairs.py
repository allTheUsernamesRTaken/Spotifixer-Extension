"""One bounded paired-supervision control after the original frequency shortcut.

Same fresh553k architecture and exact section MSE. Each exclusive query is used
once positive/once negative against two sections of the SAME recording. Activity
uses balanced text/gap BCE. This changes sampling/supervision, not architecture;
it is not a pure loss-coefficient or initialization comparison.
"""
import argparse
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
from time import time, perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from contrastive_model import ContrastiveAligner, contexts, section_contrastive
from train_contrastive import section_outputs
from data import HERE, atomic_json, sha256
from musdb_corpus import MusdbCorpus
from phone_sequence_corpus import phone_rows, row_hash
from model import STRIDE
from recovery import utc_now


def pairs(rows):
    grouped = {}; queries = {}
    for r in rows:
        if len(set(re.findall('[a-z]+', r['text'].lower()))) >= 3 and len(r['targets']) >= 12:
            grouped.setdefault(r['id'], []).append(r)
            queries[(r['id'], r['line'])] = set(contexts(r['targets']))
    result = {}
    for song, sections in grouped.items():
        for i, a in enumerate(sections):
            for b in sections[i + 1:]:
                if a['right'] > b['left'] and b['right'] > a['left']: continue
                qa = queries[(song, a['line'])]; qb = queries[(song, b['line'])]
                if len(qa - qb) >= 4 and len(qb - qa) >= 4:
                    result.setdefault(song, []).append((a, b, sorted(qa - qb), sorted(qb - qa)))
    return result


def encode(model, corpus, row, device):
    pcm, _, target, known = corpus.example(row)
    start = max(0, row['left'] - model.audio_context_frames * STRIDE)
    audio, voice = section_outputs(model, pcm, corpus.audio(row['id'])[start:row['left']].copy(), device)
    mask = torch.tensor(known, device=device)
    activity = F.binary_cross_entropy_with_logits(voice[mask], torch.tensor(target, device=device)[mask]) if mask.any() else voice.sum() * 0
    return audio, voice, activity, target, known


def matching(model, corpus, pair, device):
    a, b, qa, qb = pair
    aa, _, activity_a, _, _ = encode(model, corpus, a, device)
    bb, _, activity_b, _, _ = encode(model, corpus, b, device)
    ta = model.encode_text(torch.tensor(qa, device=device)); tb = model.encode_text(torch.tensor(qb, device=device))
    left, correct_a, wrong_b = section_contrastive(aa, ta, tb)
    right, correct_b, wrong_a = section_contrastive(bb, tb, ta)
    preference_a = (correct_a > wrong_a).float() + .5 * (correct_a == wrong_a).float()
    preference_b = (correct_b > wrong_b).float() + .5 * (correct_b == wrong_b).float()
    accuracy = (preference_a.mean() + preference_b.mean()) / 2
    return (left + right) / 2, (activity_a + activity_b) / 2, float(accuracy.detach())


def validation(model, corpus, fixed, gaps, device):
    model.eval(); losses = []; accuracies = []; gap_errors = gap_frames = 0
    with torch.no_grad():
        for pair in fixed:
            value, activity, accuracy = matching(model, corpus, pair, device)
            losses.append(float(value + .1 * activity)); accuracies.append(accuracy)
        for row in gaps:
            _, voice, _, _, known = encode(model, corpus, row, device)
            gap_frames += int(known.sum())
            gap_errors += int(((voice.sigmoid().cpu().numpy() >= .6) & known).sum())
    return {'loss': float(np.mean(losses)), 'paired_query_audio_accuracy': float(np.mean(accuracies)),
            'pairs': len(fixed), 'songs': len({p[0]['id'] for p in fixed}),
            'weak_gap_voice_false_rate': gap_errors / max(1, gap_frames), 'weak_gap_frames': gap_frames}


def fit(args):
    if time() >= args.deadline: raise TimeoutError('Work-period deadline')
    if shutil.disk_usage(args.output.parent).free < 5 * 1024**3: raise OSError('Preserve5GiB headroom')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    corpus = MusdbCorpus(args.corpus, args.review)
    train = json.loads(args.train_rows.read_text()); expected, _ = phone_rows(corpus.records['train'])
    valid, _ = phone_rows(corpus.records['valid'])
    if row_hash(train) != row_hash(expected): raise ValueError('Changed training source')
    if any(corpus.songs[r['id']]['split'] != split for split, rows in (('train', train), ('valid', valid)) for r in rows): raise ValueError('Crossed artist split')
    training = pairs(train); development = pairs(valid)
    all_dev = [p for song in sorted(development) for p in development[song]]
    fixed = [all_dev[i] for i in np.linspace(0, len(all_dev) - 1, min(48, len(all_dev)), dtype=int)]
    gaps = {split: [r for r in rows if not r['targets'] and corpus.example(r)[3].sum() >= 25]
            for split, rows in (('train', train), ('valid', valid))}
    dev_gaps = [gaps['valid'][i] for i in np.linspace(0, len(gaps['valid']) - 1, min(32, len(gaps['valid'])), dtype=int)]
    names = ('train_contrastive_pairs.py', 'train_contrastive.py', 'contrastive_model.py', 'musdb_corpus.py',
             'phone_sequence_corpus.py', 'phone_alignment.py', 'model.py', 'data.py', 'corpus.py', 'prepare_musdb.py')
    contract = {'architecture': 'causal_spectral_CNN_contextual_text_contrastive', 'initialization': 'scratch',
                'initialization_scope': 'all learned weights fresh, same seed/architecture as original weak pilot; no outside or own prior acoustic weights',
                'seed': 0, 'steps': 2000, 'lr': .001, 'warmup': 50,
                'sampling': 'uniform eligible training song, uniform contrasting lexical pair within song; one screened author gap; each exclusive query positive once/negative once in matching term',
                'loss': 'same paired section MSE +.1activity; activity averages text-pair BCE and gap BCE equally; no text matching loss on gap',
                'label_semantics': 'human-author coarse sections/words; canonical phone contexts not individual manual phone times; exclusive contexts absent from other supplied section, not new acoustic certification',
                'future_audio_seconds': 0, 'manifest_sha256': sha256(args.corpus / 'manifest.json'),
                'review_sha256': sha256(args.review), 'train_rows_sha256': row_hash(train), 'valid_rows_sha256': row_hash(valid),
                'fixed_pairs_sha256': row_hash(fixed), 'sources': {name: sha256(HERE / name) for name in names},
                'selection': 'minimum fixed48pair development matching+.1text activity loss, no highlighting selection',
                'limits': 'one supervision/sampling control after measured text-prior shortcut; different exposure and activity sampling, not architecture-only or coefficient-only effect; test untouched'}
    args.output.mkdir(parents=True, exist_ok=True); path = args.output / 'run.json'; latest = args.output / 'latest.pt'
    model = ContrastiveAligner().cuda(); optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    rng = random.Random(0); step = 0; elapsed = 0.; best = float('inf')
    if path.exists():
        run = json.loads(path.read_text())
        if run['contract'] != contract or run['status'] == 'complete': raise ValueError('Preserve completed/changed run')
        saved = torch.load(latest, map_location='cuda', weights_only=False)
        if saved['contract'] != contract: raise ValueError('Changed saved contract')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        rng.setstate(saved['rng']); torch.set_rng_state(saved['torch_rng'].cpu()); torch.cuda.set_rng_state(saved['cuda_rng'].cpu())
        step, elapsed, best = saved['step'], saved['elapsed'], saved['best']
        run['history'] = [r for r in run['history'] if r['step'] <= step]; run['draws'] = [r for r in run['draws'] if r['step'] <= step]
    else:
        source = args.output / 'source'; source.mkdir()
        for name in names: shutil.copyfile(HERE / name, source / name)
        atomic_json(args.output / 'train-rows.json', train); atomic_json(args.output / 'dev-rows.json', valid)
        atomic_json(args.output / 'fixed-pairs.json', fixed)
        run = {'schema': 1, 'status': 'preparing', 'started_at': utc_now(), 'contract': contract,
               'eligible_train_songs': len(training), 'eligible_train_pairs': sum(map(len, training.values())),
               'parameters': sum(p.numel() for p in model.parameters()), 'history': [], 'draws': []}
    started = perf_counter(); torch.cuda.reset_peak_memory_stats()
    def save(destination):
        temporary = destination.with_suffix('.tmp')
        torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'step': step, 'best': best,
                    'elapsed': elapsed + perf_counter() - started, 'contract': contract, 'rng': rng.getstate(),
                    'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state()}, temporary)
        temporary.replace(destination)
    if step == 0:
        score = validation(model, corpus, fixed, dev_gaps, 'cuda'); best = score['loss']
        run['history'].append({'step': 0, 'validation': score}); save(args.output / 'best.pt'); save(latest)
    for key in ('finished_at', 'stop_reason', 'latest_sha256'): run.pop(key, None)
    run.update(status='running', pid=os.getpid()); atomic_json(path, run)
    songs = sorted(training)
    while step < 2000:
        reason = ('review' if step >= args.stop_after else 'deadline' if time() >= args.deadline else
                  'time' if elapsed + perf_counter() - started >= 2400 else
                  'storage' if shutil.disk_usage(args.output).free < 5 * 1024**3 else
                  'request' if (args.output / 'stop-request.json').exists() else None)
        if reason: run.update(status='checkpointed_budget_stop', stop_reason=reason); break
        model.train(); optimizer.zero_grad(set_to_none=True)
        pair = rng.choice(training[rng.choice(songs)]); gap = rng.choice(gaps['train'])
        for group in optimizer.param_groups:
            group['lr'] = .001 * min(1., (step + 1) / 50) * (.1 + .9 * .5 * (1 + math.cos(math.pi * step / 2000)))
        value, activity, accuracy = matching(model, corpus, pair, 'cuda')
        _, _, gap_activity, _, _ = encode(model, corpus, gap, 'cuda')
        loss = value + .1 * (activity + gap_activity) / 2
        loss.backward(); norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        if not torch.isfinite(norm): raise ValueError('Nonfinite paired gradients')
        optimizer.step(); step += 1
        run['draws'].append({'step': step, 'song': pair[0]['id'], 'lines': [p['line'] for p in pair[:2]],
                             'gap': [gap['id'], gap['line']], 'loss': float(loss.detach()), 'training_paired_accuracy': accuracy})
        if step % 100 == 0 or step == 2000:
            score = validation(model, corpus, fixed, dev_gaps, 'cuda')
            item = {'step': step, 'validation': score, 'elapsed_seconds': elapsed + perf_counter() - started}
            run['history'].append(item)
            if score['loss'] < best: best = score['loss']; save(args.output / 'best.pt')
            save(latest); atomic_json(path, run); print(json.dumps(item), flush=True)
    save(latest)
    run.update(status='complete' if step == 2000 else run['status'], step=step, finished_at=utc_now(),
               elapsed_seconds=elapsed + perf_counter() - started, peak_gpu_bytes=torch.cuda.max_memory_allocated(), latest_sha256=sha256(latest))
    atomic_json(path, run)
    print(json.dumps({key: run[key] for key in ('status', 'step', 'eligible_train_songs', 'elapsed_seconds', 'peak_gpu_bytes')}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus', 'review', 'train-rows', 'output'): p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--stop-after', type=int, default=500); p.add_argument('--deadline', type=float, required=True)
    fit(p.parse_args())
