# Post-baseline streaming diagnostics

The overnight run established that Whisper `base.en` plus lexical matching is
not ready for first-listen highlighting. The original eight-recording result is
16.86% correct-line coverage. This lab asks which parts of that result can be
explained by recognition, lyric matching, and output scheduling before spending
time on a service or training run.

All original benchmark code and results are read only. No new model inference,
training, downloads, or paid compute occur. The original evaluation has already
been inspected: these are exploratory diagnostics, not fresh held-out scores.

## Results on the eight existing evaluation recordings

| Diagnostic | Correct-line coverage |
| --- | ---: |
| Original frozen model predictions and measured delivery times | 16.86% |
| Same predictions, artificial zero compute/queue delay | 23.33% |
| Perfect reference words/times through unchanged tracker, original schedule | 38.49% |
| Perfect reference words/times through unchanged tracker, zero delay | 56.69% |
| Perfect current-line label sampled every 2 s, original schedule | 46.74% |
| Perfect current-line label sampled every 2 s, zero delay | 66.63% |
| Perfect current-line label sampled every 1 s, zero delay | 82.41% |
| Perfect current-line label sampled every 500 ms, zero delay | 91.18% |
| Perfect current-line label sampled every 250 ms, zero delay | 95.51% |

**Only the first row is a model score.** All other rows are counterfactual or
privileged oracle diagnostics. None is an achieved accuracy or speed improvement.

Perfect words become visible only once their annotated ends have arrived and
must be completely inside the current audio window. They are then passed through
the unchanged lexical matcher. This intentionally replaces recognition and word
timing with reference information, which is unavailable in a real deployment.

The line sampler receives the correct reference label at each sample endpoint,
then holds that label until the next delivery. It chooses the latest-starting
active annotation at overlaps. It does not predict future transitions. It is
not a mathematical upper bound on all possible lyric-following algorithms.

Original schedules reuse measured service and backlog times; artificial
zero-delay variants remove both. No oracle latency has been measured. Coverage
is integrated by the original evaluator over every annotated sung interval.
Overlapping intervals are counted separately, as in the original benchmark.

## What follows from this

- Faster hardware alone cannot repair the frozen predictions: even the zero-delay
  counterfactual remains poor.
- Perfect words substantially improve coverage but the unchanged tracker still
  fails many intervals. Recognition/word timing and downstream tracking both need
  investigation; these ablations do not assign additive blame to each component.
- A two-second classify-and-hold cadence is poorly matched to the proposed 85%
  current-line-coverage target. A perfect sampled classifier reaches only 66.63%
  here. Faster observations, transition modeling, or an explicitly delayed product
  contract must be evaluated before treating that target as reasonable.
- The next model experiment should exploit the already-known lyrics directly:
  incremental CTC acoustic probabilities and an open-ended, lyric-constrained
  state tracker. This is a proposed alternative, not an established solution.
- Preserve the offline alignment/cache option, but it requires an available
  recording or a completed first pass; it does not provide Spotify future audio.

## Reproduce

From the repository root:

```powershell
& experiments/lyrics-alignment/.venv/Scripts/python.exe -m unittest discover -s experiments/streaming-diagnostics -p test_diagnostics.py -v
& experiments/lyrics-alignment/.venv/Scripts/python.exe experiments/streaming-diagnostics/diagnose.py --split development
& experiments/lyrics-alignment/.venv/Scripts/python.exe experiments/streaming-diagnostics/diagnose.py --split evaluation
```

The raw diagnostic reports are under ignored `results/`. The tracked
`development_summary.json` and `evaluation_summary.json` contain aggregate values,
interpretation, diagnostic/baseline source hashes, and original input receipts.
The script reproduces each original score before accepting its analysis.

Four focused tests check oracle word visibility, overlap/silence handling,
counterfactual schedule copying, and sample cadence/partial endpoints. The
original eight-song receipt/numerical audit also passed after these additions.

## Next run

Use [the next-run prompt](../../docs/overnight/NEXT_RUN_PROMPT.md) for a bounded
comparison. It preserves this diagnostic and the original benchmark, uses cached
weights first, and defers training and serving until the new algorithm is measured.
