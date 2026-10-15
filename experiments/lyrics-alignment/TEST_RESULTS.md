# Initial alignment setup and test results

The expanded six-checkpoint evaluation is in [MODEL_COMPARISON.md](MODEL_COMPARISON.md).
This file retains the original two-checkpoint setup results.

Run date: 2026-10-14. Branch: `experiment/lyrics-alignment`.

The local environment is installed and both pretrained models completed real
singing alignment. Accuracy is a measured baseline, not a production acceptance
test. Spotify audio capture and streaming alignment were not exercised.

## Installed environment

- Python 3.11.9 in `.venv`.
- stable-ts 2.19.1; openai-whisper 20250625.
- PyTorch and TorchAudio 2.8.0+cu128; CUDA available.
- NVIDIA GeForce RTX 4070 Laptop GPU, 8188 MiB VRAM, driver 592.82.
- FFmpeg 7.1 from imageio-ffmpeg 0.6.0, available locally in `.tools/ffmpeg`.
- Pretrained Whisper `base` and `small` weights cached in `.models/`.
- Exact installed Python package versions: [environment-lock.txt](environment-lock.txt).

## Data and method

Three English recordings from the [Children's Song Dataset (CSD)](https://zenodo.org/records/4785016),
by Choi, S.; Kim, W.; Park, S.; Yong, S.; and Nam, J. (2020), KAIST.
License: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Audio and source annotations remain in the ignored `input/csd` directory;
`input/csd/sources.json` records source attribution and file hashes.

| ID | Recording | Duration | Lyric lines |
| --- | --- | ---: | ---: |
| en001a | Alphabet | 64.800 s | 12 |
| en007a | Clementine | 76.552 s | 16 |
| en017a | Head shoulders knees and toes | 19.048 s | 4 |

The same supplied text and `original_split=True` were used for each model.
Reference boundaries were derived from each line's first/last annotated syllable.
The phoneme sequence was checked against the note CSV before deriving references.
No reference timings were supplied to the models. All lines were matched in order
without dropping poor alignments. Metrics pool the 32 lines across all recordings.
P95 uses the nearest-rank percentile. The 250 ms tolerance is an evaluation choice.

## Accuracy

| Metric across 32 lines | base | small |
| --- | ---: | ---: |
| Median absolute line-start error | 35.75 ms | 25.85 ms |
| Mean absolute line-start error | 82.78 ms | 90.93 ms |
| P95 absolute line-start error | 336.30 ms | 383.20 ms |
| Line starts within 250 ms | 27/32 (84.375%) | 27/32 (84.375%) |
| Maximum absolute line-start error | 343.20 ms | 515.20 ms |
| Median absolute line-end error | 180.30 ms | 170.25 ms |
| Line ends within 250 ms | 20/32 (62.5%) | 21/32 (65.625%) |
| Maximum absolute line-end error | 8497.20 ms | 8517.20 ms |
| Zero-duration words | 4/190 | 5/190 |

Both models emitted every expected line with finite, in-bounds timestamps and
nondecreasing word starts. Zero-duration words were counted, not removed.
The larger model improved median start error but did not improve the overall
fraction within 250 ms and had worse start-error tails in this small sample.

The multi-second end errors show that completed alignment is insufficient for
word-level karaoke. Silence handling and rejection/correction of bad boundaries
need work before relying on those timestamps. This test uses isolated singing
from one singer, not commercial tracks with instruments or overlapping vocals.
The reference note/syllable boundaries are an approximation to lyric boundaries.

## Observed GPU alignment time

| Recording | base | small |
| --- | ---: | ---: |
| en001a | 4.263 s | 2.946 s |
| en007a | 2.478 s | 3.460 s |
| en017a | 2.452 s | 2.468 s |

These are single-run wall-clock observations of `model.align`, including its
audio loading and postprocessing, and excluding model download/loading and output
serialization. Each command ran in a separate Python process. Warm-up/JIT and
system load were not controlled. These observations do not establish a speed
ranking or streaming latency. Whole recordings were available before inference.

## Other verification

- `npm test`: all 26 existing extension tests passed.
- Environment import check: stable-ts, PyTorch, TorchAudio, and portable FFmpeg.
- CUDA detection and actual GPU inference: successful.
- `pip check`: no broken requirements.
- Both model evaluations completed with all expected lines and valid timestamp
  ranges. There is no accuracy pass threshold in the evaluator.

Detailed predictions, subtitle files, console logs, run metadata, and per-line
evaluation are in `results/base/` and `results/small/` (ignored by Git). Commands
to reproduce the runs are in [README.md](README.md#reproduce-the-singing-tests).
