# Streaming pilot

## Architecture selection rationale

Scratch/fine-tuning specifies initialization; GRU/Transformer specifies the
architecture. Transformers can be trained from scratch. The implemented 5.5M /
three-GRU model is a practical baseline budget, **not an empirically optimal
configuration**. No architecture comparison has run on the new human-origin data.

CNN/recurrent/CTC systems are an established acoustic-model family, exemplified
by [Deep Speech 2](https://arxiv.org/abs/1512.02595). CNNs extract local acoustic
features, recurrence models their sequence, and [CTC](https://www.cs.toronto.edu/~graves/icml_2006.pdf)
learns ordered text without requiring a character label for every audio frame.
The singing head supplies separate vocal evidence; CTC blank is not silence.
This family precedent does not validate our exact size, frontend or three layers.

A small **streaming Conformer** is the next architectural challenger: the
[Conformer paper](https://arxiv.org/abs/2005.08100) combines convolution and
self-attention, with a 10M-parameter speech model among its experiments. Those
offline speech results do not establish low-data singing or first-listen quality.
[Emformer](https://arxiv.org/abs/2010.10759) demonstrates attention with bounded
streaming context/memory. Every candidate still needs causal/context, convolution,
normalization and actual latency checks; an attention mask alone is insufficient.

Next controlled comparison after assembling the roughly 200-song corpus:
scratch CNN/GRU versus a small scratch streaming Conformer, with common inputs,
label vocabulary/loss, tracker, data splits, context/latency limits and comparable
parameter/compute budgets. Log seeds, learning curves and actual training exposure.
Keep an initialization comparison separate: the matched CNN/GRU with its cached
pretrained CNN measures frontend initialization only; a full pretrained wav2vec2
reference changes architecture/capacity too and must be described accordingly.
Prioritize scratch as requested; no winner is assumed. Select by unseen-artist
development highlighting at comparable display precision/latency, plus gaps,
repeats, seeks, abstention and backlog. Freeze selection before untouched tests.
Do not run an architecture sweep on the three-song engineering diagnostic.

## Current implementation and data

Current source decision: the MulJam diagnostics below are preserved engineering
experiments. The owner found text/language errors; no main fit on that unverified
pilot is authorized by a positive check of different karaoke charts. Three linked
community-chart recordings now have provisionally positive owner spot checks.
DALI is the preferred larger training candidate after access, filtering and audit;
see `docs/research/HUMAN_TIMED_SOURCES.md`. Neither is certified word-level truth
by those spot checks. The owner now prioritizes **training from scratch**, having
already fine-tuned YOLO models. Every learned acoustic weight in the primary path
is random at initialization. Standard architecture/library reuse is permitted.
Pretrained models remain comparisons, with neither required to win.

The initial custom model uses the cached LibriSpeech wav2vec 2.0 convolutional
front end, a learned projection, three unidirectional GRU layers, a character CTC
head and a separate singing head. The matched scratch model has the same
architecture and randomly initialized front end. This comparison measures
**pretrained convolutional initialization**, not the value of a full pretrained
Transformer. Neither approach is required to win. Full pretrained encoders are
a secondary option if a concrete diagnosis justifies it. Full wav2vec2 speech,
MMS and a singing-adapted wav2vec2 checkpoint already failed earlier causal
baselines; don't present them as previously untried solutions.

The three-song community-chart source is implemented in `human_corpus.py` and
accepted only by `train.py --source community --mode smoke --initialization scratch`.
It pins the source manifest and actual owner report, checks converted/audio
hashes, uses supplied phrase/note/gap times and reads no alignment teacher.
Bloodbound/Brothers of Metal fit; Powerwolf development, fixed by identity before
losses. All are exposed regression recordings. This is a plumbing/learning
diagnostic with two training artists, not the roughly 200-song main pilot or an
independent generalization result. Supplied-chart gap labels may omit vocals;
they are not human-certified silence. Conservative boundary masks retain that
uncertainty. Original MulJam outputs and source snapshots remain unchanged.

The preserved windowed baseline (`model.py`) recomputes an at-most-eight-second
**received** window every240ms.
Group normalization sees that window, so this is bounded-window streaming, not
sample-causal computation. Emissions are released once their full 25 ms receptive
field plus 240 ms context has arrived. The replay charges actual preprocessing,
inference, tracking, startup and accumulated queue time before display. No final
recording normalization, vocal stem or target timing may be supplied to it.

## Incremental scratch candidate and laptop runtime

`incremental_model.py` adds a separate5,530,910-parameter CNN/three-GRU model.
It retains unconsumed inputs at each of seven valid convolutions and the GRU's
hidden state. Fixed captured PCM scaling replaces moving-window mean/std;
LayerNorm normalizes the channels of each individual frame, excluding time.
The old first-layer GroupNorm includes time, so copying cached states into the
old trained model would change its function. The new normalization, persistent
history and dropout0 require fresh training; this is not an equivalent speedup
of existing weights. Original source/checkpoints/results remain preserved.

The CNN still has25ms receptive fields and20ms stride. `IncrementalStream`
accepts1–3840-sample packets, maintains the global frame phase and bounded CNN,
hidden and pending-output buffers. Its0–480ms context setting only delays release
of causal emissions; it does not add future acoustic context. On seek/track
change, reset acoustic state and tracker together; the tracker restarts with
global text search on seeks. Random-model reset parity verifies clearing, not
successful lyric-position recovery. CTC/singing outputs and the existing tracker
otherwise have the same interface as the windowed path.

`train.py --architecture incremental --initialization scratch` primes each crop
with up to8seconds of preceding audio without gradients, then differentiates
the crop. Context is stride-aligned and bridging frames are excluded from the
crop loss while updating state. Forward outputs and gradients agree across
arbitrary chunk boundaries, and train/eval use the same deterministic recurrent
function. **Training currently truncates history; inference retains GRU state
until reset.** Test long-history drift and change the sequence/TBPTT schedule if
this mismatch matters. No long-history quality equivalence is claimed.

`benchmark_runtime.py` measured random-weight models serially on the owner's
RTX4070 Laptop8GB / i7-14700HX, FP32, four CPU threads, TF32 off. On30.72seconds
of an exposed recording at240ms cadence/context, steady acoustic P95 was:

| Implementation | CPU | GPU |
| --- | --- | --- |
| Preserved rolling-window model |524ms|58ms|
| Incremental model |35ms|11ms|

Windowed CPU accumulated20.58seconds of warm queue; other cases accumulated0.
These exclude tracker/capture/transport and cold startup, which is separately
recorded. The short probe is not a thermal/endurance or accuracy test.
Incremental training with batch4/7.20s crops plus8s no-grad priming measured
0.221s/step and1.20GiB allocated /1.71GiB reserved GPU memory. It is slower to
train than the unprimed windowed case; do not claim uniform speed improvements.
The actual trainer uses microbatch accumulation, so the batched probe is a
capacity estimate, not an epoch-time forecast.

The laptop is sufficient for this small pilot. Larger capacity, long sequences
or multi-run scaling may justify cloud after measured full-corpus throughput;
the first paid run still needs an approved concrete plan and maximum cost.
Before another substantial fit, assemble/audit better data. One-step fit plus
30s/8.88s received replays validate the new checkpoint/driver contract only.
Runtime/source hashes and verification are in
`docs/evidence/2026-10-16/incremental-runtime-v1.json`.

The incremental comparison now supports `--initialization pretrained` using only
the seven cached speech CNN kernels. Per-frame normalization and new GRU/heads
remain identical to scratch. Source tests verify only those kernels differ;
the asset SHA is recorded and never automatically downloaded. This isolates a
narrow initialization question, not a full pretrained Transformer comparison.
Both conditions passed one-step fits on author-transcribed MUSDB sections.

`musdb_corpus.py` supplies unambiguous manual sections up to12s without guessed
word splits. It excludes marked ambiguity/competing text and overlapping gap
supervision. Original studio-vocal RMS optionally supplies weak positive/negative
activity targets inside annotated sections; quiet vocal-section frames remain
unknown. This deterministic energy proxy can miss quiet singing or include
breaths/bleed. `--no-voice-proxy` ablates it; original vocals and recording-wide
target statistics never enter inference. Artist-separated train/dev and unopened
official test payloads are frozen before source labels. The owner reports all12
prepared checks seemed good without issues; source audit sample hashes bind to
the full74train/16dev corpus. The first substantial scratch fit has started,
under`LOCAL_RUN_PLAN.md`. No useful model or first-listen quality claim yet.

The lyric tracker will maintain open-ended CTC path mass over the supplied text,
with explicit line-gap states. Singing evidence gates display; blanks alone do
not mean silence. Repeated choruses retain distinct positions. Lost-position
recovery uses a separately scored rolling-window lexical matcher and abstains
when repeated text cannot identify a unique section. On seek or track change,
clear acoustic/history/display state and acquire again from received audio.
Playback position can detect discontinuities; it cannot supply lyric timestamps.

Train/dev/test are separated by artist ID and normalized name. The 50-song
training subset is nested inside 200. Existing 64 training and 10 dev recordings
remain exposed research data. The additional dev artists and official test
identities are pinned in ignored manifests. No test audio, lyrics or timestamps
have been consumed. Test labels must stay sealed until predictions and model/
tracker selection are frozen. Human-refined upstream test text/timing quality
will still need validation before being described as a highlighting reference.

Original smoke labels were unreviewed MulJam model text/times. Existing NUS CTMs
are an independent timing source for triage, not ground truth. The owner found
an extra word and a wrong-language example among three clips; quarantine the
affected songs prospectively and preserve the original results. The replacement
community-chart audit records actual human judgments separately from synthetic
browser QA. The owner reports all three linked recordings seem good; this is
a positive song-level spot check, without exact boundary corrections. Never
promote unreviewed songs to human ground truth or claim useful quality from
training loss without first-listen highlighting evaluation.

After audit repair, compare scratch/pretrained at 50 and 200 songs with identical
examples, model size, optimizer candidates, seeds, update counts, stopping rules
and tracker. Report exposure and compute; a small run does not establish scratch
scalability. Keep label repairs as a separate ablation. Select model checkpoints
on dev only, then compare coverage versus **all-displayed-time precision** against
the original NUS weighted forward baseline. Include startup/backlog, abstention,
missed lines, drift, long gaps, repeats and seek recovery. Preserve existing
evaluation denominators and gates; no training loss/offline-only success claim.

Frozen weak-pilot data sources: [MulJam v2](https://github.com/zhuole1025/LyricWhiz),
[MTG metadata and per-track audio terms](https://github.com/MTG/mtg-jamendo-dataset#license).
Metadata is CC BY-NC-SA 4.0; individual audio attributions remain attached to each
recording. This pilot is local noncommercial research. No public rollout or
external upload is authorized. Cached speech checkpoint provenance is retained
in the existing project assets; no new model download is needed for this design.
