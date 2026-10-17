"""Oracle-section retrieval diagnostic, not received highlighting.

Compare trained and fresh initialization with exactly the same lyric candidates,
plus a same-recording/different-words audio control. No training or test access.
Whole author-section boundaries are oracle inputs. Repeated phonetic text is
merged, so this deliberately does not measure repeated-occurrence localization.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import numpy as np
import torch
from contrastive_model import ContrastiveAligner, contexts
from train_contrastive import section_outputs
from data import HERE, atomic_json, sha256
from musdb_corpus import MusdbCorpus
from model import STRIDE
from recovery import utc_now
from phone_sequence_corpus import phone_rows, row_hash


def lexical(row):
    return len(set(re.findall(r"[a-z]+", row['text'].lower()))) >= 3 and len(row['targets']) >= 12


def probe(args):
    if args.output.exists() or args.output.with_suffix('.source.py').exists(): raise FileExistsError('Preserve frozen retrieval probe')
    torch.set_num_threads(4)
    run = json.loads((args.training / 'run.json').read_text())
    if run['status'] not in ('complete', 'checkpointed_budget_stop'): raise ValueError('Require stopped training')
    checkpoint = args.training / 'latest.pt'; digest = sha256(checkpoint)
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if digest != run['latest_sha256'] or state['contract'] != run['contract']: raise ValueError('Frozen source mismatch')
    for name, value in state['contract']['sources'].items():
        if sha256(HERE / name) != value: raise ValueError('Changed source: ' + name)
    corpus = MusdbCorpus(args.corpus, args.review)
    if sha256(args.corpus / 'manifest.json') != state['contract']['manifest_sha256']: raise ValueError('Changed corpus')
    results = []
    override = None
    if args.dev_rows is not None:
        override = json.loads(args.dev_rows.read_text())
        expected, _ = phone_rows(corpus.records['valid'])
        if row_hash(override) != row_hash(expected): raise ValueError('Expected full original artist-held-out development rows')
    for split, file in (('train', 'train-rows.json'), ('valid', 'dev-rows.json')):
        rows = override if split == 'valid' and override is not None else json.loads((args.training / file).read_text())
        if any(corpus.songs[r['id']]['split'] != split for r in rows): raise ValueError('Crossed split')
        by_song = {}
        for row in rows:
            if row['targets']: by_song.setdefault(row['id'], []).append(row)
        accepted = []
        for row in rows:
            if not lexical(row): continue
            alternatives = [other for other in by_song[row['id']] if lexical(other)
                            and other['targets'] != row['targets'] and
                            (other['right'] <= row['left'] or other['left'] >= row['right'])]
            if not alternatives: continue
            # Recording/label/duration metadata only, selected before predictions.
            wrong = min(alternatives, key=lambda other: (abs((other['right'] - other['left']) - (row['right'] - row['left'])), other['line']))
            accepted.append((row, wrong))
        selected = [accepted[i] for i in np.linspace(0, len(accepted) - 1, min(args.maximum, len(accepted)), dtype=int)]
        if not selected: raise ValueError('No matched lexical section controls')
        for initialization in ('fresh', 'trained'):
            model = ContrastiveAligner(state['contract']['seed']).to(args.device).eval()
            if initialization == 'trained': model.load_state_dict(state['model'])
            cache = {}; candidates = {}; records = []
            with torch.no_grad():
                for row, wrong in selected:
                    song = row['id']
                    if song not in candidates:
                        unique = sorted({tuple(r['targets']) for r in by_song[song]})
                        matrices = [model.encode_text(torch.tensor(contexts(tokens), device=args.device)) for tokens in unique]
                        candidates[song] = (unique, matrices)
                    tokens, matrices = candidates[song]
                    target = tokens.index(tuple(row['targets']))
                    scores = []
                    for source in (row, wrong):
                        key = (song, source['line'])
                        if key not in cache:
                            pcm, _, _, _ = corpus.example(source)
                            start = max(0, source['left'] - model.audio_context_frames * STRIDE)
                            prefix = corpus.audio(song)[start:source['left']].copy()
                            cache[key] = section_outputs(model, pcm, prefix, args.device)[0]
                        audio = cache[key]
                        score = torch.stack([(audio @ matrix.T).amax(0).mean() for matrix in matrices]).cpu().numpy()
                        # Ties receive their mean rank; top1 requires a unique best.
                        rank = 1 + int(np.sum(score > score[target])) + .5 * (int(np.sum(score == score[target])) - 1)
                        scores.append({'top1': bool(rank == 1), 'rank': rank, 'reciprocal_rank': 1 / rank,
                                       'margin': float(score[target] - np.max(np.delete(score, target)))})
                    records.append({'id': song, 'line': row['line'], 'wrong_line': wrong['line'],
                                    'seconds': (row['right'] - row['left']) / 16000,
                                    'wrong_seconds': (wrong['right'] - wrong['left']) / 16000,
                                    'candidates': len(tokens), 'matching': scores[0], 'wrong_audio': scores[1]})
            summary = {'split': split, 'initialization': initialization, 'sections': len(records),
                       'songs': len({r['id'] for r in records}),
                       'uniform_chance_top1': float(np.mean([1 / r['candidates'] for r in records]))}
            for mode in ('matching', 'wrong_audio'):
                summary[mode] = {metric: float(np.mean([r[mode][metric] for r in records])) for metric in ('top1', 'rank', 'reciprocal_rank', 'margin')}
            results.append({'summary': summary, 'records': records})
    if sha256(checkpoint) != digest: raise ValueError('Checkpoint changed during probe')
    report = {'schema': 1, 'recorded_at': utc_now(), 'checkpoint_sha256': digest, 'step': state['step'],
              'training_run_sha256': sha256(args.training / 'run.json'), 'source_sha256': sha256(Path(__file__)),
              'manifest_sha256': state['contract']['manifest_sha256'], 'device': args.device, 'results': results,
              'development_rows_sha256': row_hash(override) if override is not None else sha256(args.training / 'dev-rows.json'),
              'development_override': str(args.dev_rows) if args.dev_rows is not None else None,
              'limits': 'oracle whole author-section boundaries; training and exposed artist-held-out development only; no test; whole sections can contain multiple lines; duplicate phonetic text merged, not occurrence accuracy; nearest-duration wrong lexical section from same recording, not exact duration matching; fresh/trained use identical candidates and pairs; scores not calibrated; no highlighting or latency claim'}
    shutil.copyfile(__file__, args.output.with_suffix('.source.py'))
    atomic_json(args.output, report)
    print(json.dumps([r['summary'] for r in results]), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('training', 'corpus', 'review', 'output'): parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--maximum', type=int, default=32)
    parser.add_argument('--dev-rows', type=Path, help='Use full original development rows for a common candidate comparison')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    probe(parser.parse_args())
