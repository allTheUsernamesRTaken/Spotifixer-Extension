"""Can the unchanged scratch encoder/MSE fit two balanced training sections?

Engineering overfit check only, not new label certification or generalization.
Each exclusive text context is positive once and negative once per update,
against sections from the SAME recording. A text-only constant score cannot
reduce the balanced matching loss below0.5. No activity/CTC loss or new assets.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
from time import time, perf_counter
import torch
from contrastive_model import ContrastiveAligner, contexts, section_contrastive
from train_contrastive import section_outputs
from data import HERE, atomic_json, sha256
from musdb_corpus import MusdbCorpus
from model import STRIDE
from recovery import utc_now


def fit(args):
    if args.output.exists(): raise FileExistsError('Preserve engineering sanity run')
    if time() >= args.deadline: raise TimeoutError('Work-period deadline')
    torch.set_num_threads(4)
    corpus = MusdbCorpus(args.corpus, args.review)
    rows = json.loads(args.train_rows.read_text())
    eligible = [r for r in rows if len(set(re.findall('[a-z]+', r['text'].lower()))) >= 3
                and 3 * 16000 <= r['right'] - r['left'] <= 9 * 16000]
    pair = None
    for a in eligible:
        for b in eligible:
            if a['id'] != b['id'] or b['left'] < a['right']: continue
            qa, qb = set(contexts(a['targets'])), set(contexts(b['targets']))
            if len(qa - qb) >= 8 and len(qb - qa) >= 8 and len(qa & qb) / len(qa | qb) <= .2:
                pair = (a, b); break
        if pair: break
    if pair is None: raise ValueError('No metadata-eligible contrasting same-recording pair')
    if any(corpus.songs[r['id']]['split'] != 'train' for r in pair): raise ValueError('Training only')
    sets = [set(contexts(r['targets'])) for r in pair]
    unique = [sorted(sets[0] - sets[1]), sorted(sets[1] - sets[0])]
    args.output.mkdir()
    sources = {name: sha256(HERE / name) for name in ('sanity_contrastive_pairs.py', 'contrastive_model.py', 'train_contrastive.py')}
    for name in sources: shutil.copyfile(HERE / name, args.output / name)
    atomic_json(args.output / 'pair.json', list(pair))
    model = ContrastiveAligner().cuda()
    query = [torch.tensor(q, device='cuda') for q in unique]
    audio = []
    for row in pair:
        pcm, _, _, _ = corpus.example(row)
        start = max(0, row['left'] - model.audio_context_frames * STRIDE)
        prefix = corpus.audio(row['id'])[start:row['left']].copy()
        audio.append((pcm, prefix))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    history = []; started = perf_counter(); stop = 'step_limit'

    def measure():
        encoded = [section_outputs(model, pcm, prefix, 'cuda')[0] for pcm, prefix in audio]
        text = [model.encode_text(q) for q in query]
        first, aa, ab = section_contrastive(encoded[0], text[0], text[1])
        second, bb, ba = section_contrastive(encoded[1], text[1], text[0])
        accuracy = ((aa > ba).float().mean() + (bb > ab).float().mean()) / 2
        return (first + second) / 2, float(accuracy.detach())

    for step in range(301):
        if time() >= args.deadline: stop = 'deadline'; break
        if step % 25 == 0:
            model.eval()
            with torch.no_grad(): value, accuracy = measure()
            item = {'step': step, 'loss': float(value), 'query_audio_accuracy': accuracy,
                    'elapsed_seconds': perf_counter() - started}
            history.append(item); print(json.dumps(item), flush=True)
            if step >= 50 and float(value) < .1 and accuracy >= .95:
                stop = 'engineering_fit'; break
            if step == 300: break
        model.train(); optimizer.zero_grad(set_to_none=True)
        loss, _ = measure(); loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        if not torch.isfinite(norm): raise ValueError('Nonfinite sanity gradient')
        optimizer.step()
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'step': step}, args.output / 'checkpoint.pt')
    report = {'schema': 1, 'recorded_at': utc_now(), 'status': 'complete', 'stop_reason': stop,
              'manifest_sha256': sha256(args.corpus / 'manifest.json'), 'train_rows_sha256': sha256(args.train_rows),
              'sources': sources, 'pair': [{'id': r['id'], 'line': r['line'], 'text': r['text']} for r in pair],
              'exclusive_queries': [len(q) for q in unique], 'history': history,
              'limits': 'same-recording two-section training memorization only; exact original MSE, fresh weights, balanced query usage; source words/canonical contexts not phonetic-time gold; voice head untrained; no test/generalization/highlighting claim'}
    atomic_json(args.output / 'run.json', report)
    print(json.dumps({'stop_reason': stop, 'last': history[-1]}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus', 'review', 'train-rows', 'output'): p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--deadline', type=float, required=True)
    fit(p.parse_args())
