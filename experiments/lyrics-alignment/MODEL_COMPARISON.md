# Six-model lyric alignment comparison

Run date: 2026-10-14. Branch: `experiment/lyrics-alignment`.

The original runs used pretrained OpenAI Whisper `base` and `small` multilingual
checkpoints through stable-ts 2.19.1/openai-whisper 20250625. Four additional
checkpoints were then evaluated on the same three recordings. No models were
trained or fine-tuned. Full source URLs, weight hashes, and model dimensions are
recorded in [model_inventory.json](model_inventory.json). Its parameter counts
count actual parameter tensors, excluding fixed buffers; these differ from
nominal sizes in model documentation. Whisper file hashes were verified against
the hashes in the official download URLs.

## Models and methods

| Result directory | Pretrained checkpoint | Alignment method |
| --- | --- | --- |
| base | Whisper `base`, multilingual | stable-ts attention/DTW |
| small | Whisper `small`, multilingual | stable-ts attention/DTW |
| base.en | Whisper `base.en`, English-only | stable-ts attention/DTW |
| medium.en | Whisper `medium.en`, English-only | stable-ts attention/DTW |
| wav2vec2-base-960h | TorchAudio `WAV2VEC2_ASR_BASE_960H` | Character CTC alignment |
| mms-fa | TorchAudio `MMS_FA`, Meta multilingual alignment model | Character CTC alignment |

Primary references: [Whisper](https://github.com/openai/whisper),
[stable-ts](https://github.com/jianfch/stable-ts#alignment),
[Wav2Vec2 checkpoint](https://docs.pytorch.org/audio/2.8/generated/torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H.html),
[MMS-FA checkpoint](https://docs.pytorch.org/audio/2.8/generated/torchaudio.pipelines.MMS_FA.html),
[CTC implementation](https://docs.pytorch.org/audio/2.8/tutorials/ctc_forced_alignment_api_tutorial.html).
MMS-FA is CC BY-NC 4.0. The CTC API is deprecated upstream and requires the pinned
TorchAudio 2.8 environment for these reproduction commands.

## Line-start accuracy across 32 lines

| Checkpoint | Median absolute error | Mean absolute error | P95 absolute error | Within 250 ms | Worst error |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 35.75 ms | 82.78 ms | 336.30 ms | 27/32 (84.4%) | 343.20 ms |
| small | 25.85 ms | 90.93 ms | 383.20 ms | 27/32 (84.4%) | 515.20 ms |
| base.en | 35.45 ms | 87.38 ms | 420.00 ms | 29/32 (90.6%) | 653.80 ms |
| medium.en | 107.05 ms | 191.25 ms | 545.70 ms | 23/32 (71.9%) | 694.00 ms |
| wav2vec2-base-960h | 69.40 ms | 161.13 ms | 765.00 ms | 25/32 (78.1%) | 836.00 ms |
| mms-fa | 53.55 ms | 113.86 ms | 616.00 ms | 29/32 (90.6%) | 1181.70 ms |

## Line endings and zero-duration words

| Checkpoint | Median absolute end error | Ends within 250 ms | Worst end error | Zero-duration words |
| --- | ---: | ---: | ---: | ---: |
| base | 180.30 ms | 20/32 (62.5%) | 8.4972 s | 4/190 |
| small | 170.25 ms | 21/32 (65.6%) | 8.5172 s | 5/190 |
| base.en | 296.65 ms | 12/32 (37.5%) | 8.4972 s | 1/190 |
| medium.en | 53.35 ms | 26/32 (81.3%) | 8.5972 s | 6/190 |
| wav2vec2-base-960h | 126.10 ms | 22/32 (68.8%) | 1.1275 s | 0/190 |
| mms-fa | 101.50 ms | 20/32 (62.5%) | 7.6232 s | 0/190 |

## Observed GPU alignment time

| Checkpoint | en001a (64.800 s) | en007a (76.552 s) | en017a (19.048 s) |
| --- | ---: | ---: | ---: |
| base | 4.263 s | 2.478 s | 2.452 s |
| small | 2.946 s | 3.460 s | 2.468 s |
| base.en | 2.637 s | 2.891 s | 1.447 s |
| medium.en | 3.514 s | 4.076 s | 2.714 s |
| wav2vec2-base-960h | 0.460 s | 0.517 s | 0.308 s |
| mms-fa | 0.960 s | 1.106 s | 0.473 s |

Times are single-run wall-clock observations, including decoding and alignment/
postprocessing, excluding model download/loading and output serialization. Each
run was a separate Python process; runs were sequential. CTC timers synchronize
CUDA; Whisper returns CPU timestamp data before its timer stops. Warm-up/JIT,
clock speeds, and system load were not controlled. This is not a formal speed
benchmark or a streaming-latency measurement: each full recording was available
before inference. Hardware: RTX 4070 Laptop GPU, 8188 MiB, driver 592.82.

## Interpretation

`base.en` and MMS-FA tie at 29/32 starts within 250 ms. `base.en` has better
median and worst-case start errors here. MMS-FA completes alignment faster in
these runs but still has a 1.18 s start outlier and a 7.62 s end outlier.
Wav2Vec2 has weaker starts while avoiding the largest end errors. `medium.en`
improves most endings but loses start accuracy and retains an 8.60 s end outlier.
Increasing Whisper size did not consistently improve the task. No checkpoint
wins every metric.

Retain `base.en` and MMS-FA as candidates for a next prototype, then expand the
evaluation before choosing. Word-boundary accuracy was not scored against word
annotations; only lyric-line boundaries and zero-duration words were evaluated.
None of these results establish reliable word-level karaoke or live alignment.

## Data, fairness, and reproduction

The three examples are en001a (Alphabet, 12 lines), en007a (Clementine, 16 lines),
and en017a (Head shoulders knees and toes, 4 lines), from the
[Children's Song Dataset](https://zenodo.org/records/4785016). CSD is by Choi, S.;
Kim, W.; Park, S.; Yong, S.; and Nam, J. (2020), KAIST, licensed
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
These are isolated vocals from one singer, totaling 160.4 seconds, not music
mixes or a broad held-out evaluation. Pretraining overlap is unknown.

Every model receives the same supplied lyric lines, with model-appropriate text
normalization, and no reference timestamps. Whisper uses English and
`original_split=True`. CTC uses whole-waveform emissions and no stable-ts silence
adjustment or refinement. Frame indices map to seconds using duration/emission
count. Words are grouped into the original lyric lines. See the runner comments
and [README.md](README.md) for normalization and reproduction commands.

References use the first/last annotated syllable in each line, approximating
lyric boundaries. Their phoneme sequence was verified against the note CSV.
The evaluator requires all expected lines in order and pools all 32 lines without
dropping difficult examples. P95 uses nearest rank; 250 ms is a chosen tolerance.
All six outputs passed finite/in-bounds and nondecreasing word-start checks.
No accuracy pass mark is imposed. No new Python dependencies were needed for
the CTC comparison. Spotify capture and streaming inference were not tested.

Detailed evaluations are in the ignored `results/<model>/evaluation.json` files;
recordings and source hashes are in `input/csd/`. The original extension tests
passed during setup; no extension code changed in this comparison.
