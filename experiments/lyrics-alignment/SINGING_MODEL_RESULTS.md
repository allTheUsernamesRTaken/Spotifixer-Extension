# Singing-model feasibility results

Run date: 2026-10-14. Branch: `experiment/lyrics-alignment`.

**AutoLyrixAlign was the strongest candidate on these recordings.** On two full
music mixes it placed 102/114 lyric-line starts and 576/629 word starts within
250 ms of the annotations. Its median line-start error was 49.86 ms, but its
worst line-start error was 13.39 seconds. This supports an offline alignment
prototype with review/fallbacks; it does not establish reliable first-listen
streaming sync or universally accurate karaoke.

All three singing specialists were installed and actually executed: SOFA,
STARS, and AutoLyrixAlign. No model was trained or fine-tuned. Six speech-model
baselines were tested previously; selected baselines were also run on the new
music mixes. These are small feasibility experiments, not a representative
held-out benchmark.

## Recordings and evaluation

| Dataset | Recording | Duration | Lines | Words |
| --- | --- | ---: | ---: | ---: |
| CSD, isolated vocals | en001a: Alphabet | 64.800 s | 12 | 81 |
| CSD, isolated vocals | en007a: Clementine | 76.552 s | 16 | 78 |
| CSD, isolated vocals | en017a: Head shoulders knees and toes | 19.048 s | 4 | 31 |
| Jamendo, full music mix | jam01: Avercage - Embers | 242.557 s | 42 | 189 |
| Jamendo, full music mix | jam02: Rxbyn - Bad Side | 216.555 s | 72 | 440 |

The [CSD recordings](https://zenodo.org/records/4785016) are from one singer,
licensed CC BY-NC-SA 4.0, by Choi et al., KAIST (2020). The two convenience
samples from [JamendoLyrics](https://huggingface.co/datasets/jamendolyrics/jamendolyrics)
are licensed CC BY-NC-SA and CC BY respectively. The downloader saves the
original metadata, attribution, and source hashes. Jamendo provides actual
word and line reference boundaries; these are downloaded alongside the audio.

Every method receives the supplied lyrics in performance order. Aligners never
read reference timestamps. The evaluator rejects missing/reordered lines or
words, nonfinite/out-of-range times, and nonmonotonic word starts. Every expected
line/word is retained in the scores. CSD has line-reference evaluation only;
Jamendo additionally has word-reference evaluation. P95 uses nearest rank and
250 ms is our chosen tolerance, not a universal karaoke standard.

## Exact singing models

| Model | Checkpoint and execution |
| --- | --- |
| SOFA English | Community `tgm_sofa_v005.ckpt` with matching dictionary; upstream SOFA `predict_step`, force mode |
| STARS bilingual | `stars_chinese_english_bilingual/model_ckpt_steps_300000.ckpt`; upstream inference without reference phone/word durations |
| NUS AutoLyrixAlign | Released Kaldi CNN-TDNN bundle, `exp_asru_PHON/chain/cnn-tdnn_sp/final.mdl`; CPU in its Python 2.7 Singularity image |
| Vocal separation | Demucs 4.0.1 `htdemucs`, checkpoint `955717e8-8726e21a.th`; seed 0, one shift, overlap 0.25 |

Code revisions, download URLs and SHA-256 hashes are in
[specialist_inventory.json](specialist_inventory.json). The SOFA checkpoint is
the [English v005 release](https://github.com/spicytigermeat/SOFA-Models/releases/tag/v0.0.5),
whose author reports 11.6 hours of training data. It is not the Chinese SOFA
checkpoint used in the STARS paper's comparison.

SOFA scores raw word boundaries without its optional breath detector or exporter
gap adjustment. STARS runs its extra annotation heads even when MIDI output is
disabled; the published config uses Parselmouth pitch extraction while also
initializing RMVPE. These details matter when interpreting timings. All runners
and normalization choices are documented in [SPECIALIST_SETUP.md](SPECIALIST_SETUP.md).

## Full music mixes: 114 line starts

All errors below are absolute line-start errors. Lower errors are better.

| Model, original mix input | Median | Mean | P95 | Within 250 ms |
| --- | ---: | ---: | ---: | ---: |
| AutoLyrixAlign | 49.86 ms | 274.22 ms | 976.55 ms | 102/114 (89.5%) |
| Whisper base.en / stable-ts | 351.46 ms | 686.15 ms | 2512.83 ms | 47/114 (41.2%) |
| MMS-FA, chunked acoustic emissions | 1046.48 ms | 11603.98 ms | 38437.35 ms | 54/114 (47.4%) |
| SOFA English | 3244.18 ms | 8410.77 ms | 37552.50 ms | 22/114 (19.3%) |
| STARS bilingual | 15271.64 ms | 21670.89 ms | 63628.31 ms | 4/114 (3.5%) |

SOFA/STARS were trained for singing annotations on shorter vocal segments;
whole-song music mixes expose a substantial deployment mismatch. The following
ablations test practical preprocessing instead of treating the raw-song result
as the final verdict on those models.

## Separation and automatic coarse-to-fine refinement

Demucs separates the original stereo MP3. The vocal stem is averaged to mono,
without trimming or shifting its timeline. Coarse-to-fine runs use **raw-mix
Whisper base.en predictions** to create disjoint three-line chunks, then refine
the separated vocals with SOFA or STARS. Internal cuts are midpoint estimates;
outer edges have 1.5 s padding. There are 14 chunks for Embers and 24 for Bad Side.

| Pipeline | Median start error | Starts within 250 ms | Worst start error |
| --- | ---: | ---: | ---: |
| Separated vocals -> Whisper base.en | 232.61 ms | 58/114 (50.9%) | 29.015 s |
| Separated vocals -> SOFA | 227.84 ms | 59/114 (51.8%) | 32.386 s |
| Separated vocals -> MMS-FA | 2421.67 ms | 53/114 (46.5%) | 55.557 s |
| Separated vocals -> STARS | 1805.93 ms | 32/114 (28.1%) | 57.378 s |
| Whisper coarse -> separated vocals -> SOFA | 101.87 ms | 77/114 (67.5%) | 4.059 s |
| Whisper coarse -> separated vocals -> STARS | 391.44 ms | 42/114 (36.8%) | 10.609 s |

SOFA benefits considerably from separation and coarse segmentation. Separation
did not reliably improve every model. The SOFA hybrid has a smaller worst start
error here than AutoLyrixAlign, while AutoLyrixAlign wins median accuracy and
the 250 ms success fraction. The hybrid still inherits coarse localization errors.

An initial overlapping-crop implementation produced conflicting word timestamps
and was rejected. The final implementation uses disjoint cuts. STARS pads mel
frames to a multiple of 16; the wrapper trims only spill beyond the real crop
duration, bounded by the published frame/hop configuration. Seven word intervals
were clipped, by at most 73.307 ms; all words remain in the evaluation.

![Empirical line-start error distributions](singing_alignment_errors.png)

## Word timing and published benchmark cross-check

AutoLyrixAlign's pooled Jamendo word-start errors: median **48.63 ms**, mean
**288.82 ms**, P95 **687.44 ms**, 576/629 within 250 ms. Word ends: median
54.57 ms, 540/629 within 250 ms. Line ends are less consistently accurate:
72/114 within 250 ms. These differences matter for word-highlight karaoke.

The [official MIREX 2019 results](https://music-ir.org/mirex/wiki/2019:Automatic_Lyrics-to-Audio_Alignment_Results)
provide a useful independent cross-check for the released NUS system (GYL1):

| Song | Published mean absolute word-start error | Local mean absolute word-start error |
| --- | ---: | ---: |
| Avercage - Embers | 0.753 s | 0.767 s |
| Rxbyn - Bad Side | 0.088 s | 0.084 s |

The close values support that the local installation is behaving as expected.
They are not an exact replication: the downloaded dataset has revised annotations
and our wrapper uses FFmpeg resampling. MIREX reports a 0.22 s Jamendo aggregate
over its broader test set; that is not our two-song pooled score.

The [STARS paper](https://arxiv.org/html/2507.06670v1) reports Chinese-data BER
18.6 versus SOFA 20.9 and MFA 40.3, with a 20 ms boundary tolerance. Its bilingual
variant reports BER 19.4 and IOU 75.6. That comparison is neither an English-only
music-mix benchmark nor the line-start metric used here, so it does not imply
STARS should outperform the other models on these two songs.

## Isolated singing: 32 line starts

| Model | Median start error | Within 250 ms |
| --- | ---: | ---: |
| AutoLyrixAlign | 15.45 ms | 32/32 |
| SOFA English | 40.75 ms | 30/32 |
| STARS bilingual | 59.00 ms | 25/32 |
| Whisper base.en | 35.45 ms | 29/32 |
| MMS-FA | 53.55 ms | 29/32 |
| Whisper base | 35.75 ms | 27/32 |
| Whisper small | 25.85 ms | 27/32 |
| Whisper medium.en | 107.05 ms | 23/32 |
| Wav2Vec2-base-960h | 69.40 ms | 25/32 |

Clean singing results substantially overestimate performance on music mixes.
SOFA has a 5.72 s repeated-line outlier even in CSD. AutoLyrixAlign maps the OOV
word `topses` to its released `BREATH*` fallback; this substitution is explicitly
recorded and included in scoring. SOFA/STARS use recorded g2p-en fallbacks instead.
The six original baselines and ending errors are detailed in [MODEL_COMPARISON.md](MODEL_COMPARISON.md).

## Runtime and local feasibility

Hardware: RTX 4070 Laptop GPU, 8188 MiB VRAM, driver 592.82. GPU models use
PyTorch/TorchAudio 2.8.0+cu128 in Python 3.11.9. AutoLyrixAlign uses CPU in WSL
Ubuntu-24.04/SingularityCE 4.1.1, with bundled Python 2.7/Kaldi.

| Work | Observed time |
| --- | --- |
| AutoLyrixAlign, one batch of all five recordings (~619.5 s audio) | 327 s including shared graph loading, features and CTM export |
| Whisper base.en, original mixes (Embers / Bad Side) | 4.673 / 3.513 s alignment, excluding loading |
| MMS-FA, original mixes | 2.576 / 2.449 s alignment, excluding loading |
| SOFA, original mixes | 5.446 / 7.690 s alignment, excluding loading |
| STARS, original mixes | 160.887 / 286.032 s upstream pipeline, including loading |
| Demucs separation | 7.497 / 5.917 s, excluding 0.248 s shared loading |
| SOFA refinement after coarse segmentation | 1.385 / 1.601 s, excluding loading and initial crop preparation |
| STARS refinement after coarse segmentation | 13.253 / 14.865 s upstream pipeline, including loading |

These are single observations with different timer scopes. Some independent
CPU/GPU jobs overlapped, caches/warm-up were not controlled, and downloads are
excluded. They are feasibility evidence, not a controlled speed ranking or an
end-to-end streaming latency benchmark. Whole-song STARS spends substantial
time in its upstream Python Viterbi loop. Shorter chunks reduce that cost.

AutoLyrixAlign's graph loader used roughly 13 GB RAM; its authors recommend
about 20 GB. Its archive is ~4 GB and extracted bundle ~14 GB. STARS peaked at
about 3.8 GiB allocated CUDA memory on the original mixes and under 0.9 GiB on
the refinement chunks. These installations run locally, but the legacy Kaldi
bundle is a substantial dependency for a small extension.

## Implications for the extension

Use AutoLyrixAlign as the current **offline accuracy reference**. A local Python/
WSL helper can generate timestamp files from an available recording, cache them
for that exact track/version, and let the extension select the active line using
Spotify's playback position. The faster Whisper + separation + SOFA pipeline is
an alternative worth evaluating on a larger set before choosing a production path.

All tests had the entire recording available before inference. None establish
that an extension can obtain Spotify audio ahead of playback, or that these
offline aligners work on an unfinished live buffer. First-listen sync still
needs a separate incremental design: capture available audio, track the lyric
position, align a limited text/audio window, and handle uncertainty and seeks.

The lyrics were correct for each tested performance. Missing/reordered verses,
ad-libs, multiple singers, alternate versions, and lyrics.com transcription
differences remain untested. Training-data overlap is unknown. The large outliers
must be addressed before treating any output as reliable karaoke timing.

## Saved evidence and checks

- [benchmark_summary.json](benchmark_summary.json): compact per-model/per-song
  metrics, runtime metadata, attribution and audio hashes.
- `results/<model>/evaluation.json`, `results/jamendo/...` and
  `results/jamendo-vocals/...`: full per-line errors, raw alignments, SRTs and logs.
- [SPECIALIST_SETUP.md](SPECIALIST_SETUP.md): exact setup and reproduction commands.
- [environment-specialists-lock.txt](environment-specialists-lock.txt): installed
  package versions; [specialist_inventory.json](specialist_inventory.json): code/weight provenance.

Every completed suite passed strict evaluation. Python syntax checks, shell
syntax checks and `pip check` passed. The extension's 26 tests passed during
initial setup; core extension files were unchanged in this evaluation.
