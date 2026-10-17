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

The first full manual-data fit was stopped at its1000update checkpoint: dev
greedy CER remained100%, and a500checkpoint diagnosis produced essentially the
same probabilities for real and zeroed crop audio (mean absolute change~1.5e-8).
A layer-flow sample found51.65% of recurrent units above.99absolute activation,
with CNN CTC-gradient norm.000652versus7.79at the output head. This is evidence
of a degenerate optimization solution, not evidence that more data is useless
or scratch architectures cannot work. Frozen diagnostics/source/checkpoint and
stop receipt remain under `results/scratch-learning-diagnosis-v1` and
`docs/evidence/2026-10-16/scratch-collapse-v1.json`.

v2 changes only the learnable CTC blank intercept at initialization. A training-
only character/frame density heuristic gives blank prior.920283 at zero hidden
activation; all other weights, data, losses, optimizer and seed remain matched.
Tests verify only that intercept changes. This is an experimental initialization
repair, not a proven convergence fix or pretraining. [Zeyer et al.2021](https://arxiv.org/abs/2105.14849)
analyze CTC degeneracy; [Huang et al.2024](https://arxiv.org/abs/2406.02560) address
alignment peakiness with label priors. Our bias initialization does not implement
their loss changes, and neither paper establishes singing/streaming success here.

Replay now snapshots the checkpoint before loading/hashing it, processes the
actual final partial packet for incremental models, and defaults their emission
release delay to0because they use no future context. The legacy windowed default
remains240ms and its exact-packet behavior is preserved. Explicit delay settings
still allow matched probes; this is not intentional delayed playback. CPU mode
permits local inference without occupying the heavy GPU job lock. Two independent
tests validate exact received tail/limit samples and real CPU replay/checkpoint
immutability against the existing availability-aware event validator.

The blank-bias repair also failed to produce greedy text at250/500updates;
the250checkpoint remained almost audio-independent (~5e-7mean probability
change vs silence). It was stopped with its500checkpoint intact. A matched
500update CNN-pretrained control then completed with100%devCER. Data/source/
optimizer/seed/actual500update exposure match the scratch v2arm. The control
shows more audio dependence (~2.6e-4on8text samples) but still empty greedy text.
This short convergence/initialization comparison is neither a full pretrained-
encoder test nor evidence that either initialization cannot learn after training.

`mel_model.py` is the next scratch architecture candidate: fixed25msHann/rFFT,
80triangular mel bands plus log energy at20ms cadence, linear256projection,
four residual causal convolutions with1/2/4/8dilation and three256uniGRUs.
Every learned weight is fresh. There are2,068,766parameters, changing feature
architecture and capacity versus the5.53Mraw-wave model; do not attribute any
gain solely to spectral processing or call this an initialization-only ablation.
Fixed per-frame signal processing and residual paths give a direct spectral
signal whose variation does not depend on first learning seven waveform layers.
This is a reasoned candidate, not a proven best architecture.

Four exposed MusicDelta training sections provided a CPU capacity check:
200updates reduced greedyCER100%→46.43%. This is memorization/learning plumbing,
not generalization, a model selection test, data scaling or highlighting success.
An independent random-weight runtime probe at the same240mscadence/context and
FP32/fourCPUthreads measured acousticP95 **5.94msCPU/3.41msGPU**, zero warm backlog
on30.72s. Batch4/7.20scrop+8spriming training used125.0MBallocated and0.0736s/step;
actual trainer microbatch accumulation differs. Retained state9128float32elements.
Neither capture/tracker/transport nor long thermal behavior is included.
The full74song scratch spectral fit launched with the same loss/data/
optimizer/empiricalblankprior, eval250,10kupdate/3600scumulative cap. Auxiliary
learning/gradient/sensitivity checks and actual received highlighting still decide
whether to continue; runtime and small overfitting alone cannot pass product gates.

Subsequent measured result: that scratch fit checkpointed its time limit at7180
updates; last evaluated7000devCER87.72%, best observed6500CER85.56%. Complete
jam01replays at5000/7180both have0%correct coverage. The terminal checkpoint
displays1.208sincorrectly; all42lines missed. Preserve this failure and diagnose
optimization/lexical evidence rather than scaling blindly. Actual elapsed3905.84s
exceeded requested3600s; the old trainer records a shared budget-stop status.

The lyric tracker will maintain open-ended CTC path mass over the supplied text,
with explicit line-gap states. Singing evidence gates display; blanks alone do
not mean silence. Repeated choruses retain distinct positions. Lost-position
recovery uses a separately scored rolling-window lexical matcher and abstains
when repeated text cannot identify a unique section. On seek or track change,
clear acoustic/history/display state and acquire again from received audio.
Playback position can detect discontinuities; it cannot supply lyric timestamps.

`stream_session.py` now implements the received-packet/controller boundary for
either candidate. Pauses, seeks, dropped packets and large clock discontinuities
reset acoustic and tracker state together; duplicate packets reject before
mutation. Displays expire after two absent240ms packets and inference errors
clear prior state. Generation/track identity accompanies predictions so the
consumer can reject old responses after a reset. This is experimental Python
logic. An opt-in CPU helper now connects it to the real extension worklet,
background and content renderer, separate from completed-recording cache mode.
Controlled captured-audio testing passed pauses, seeks, metadata track change and
stop;13actual model packets all abstained. The metadata change reuses one exposed
CSDrecording; no Spotify catalog quality claim. Visible nonempty expiry tests
inject predictions and are distinct from acoustic quality evidence.

The secondary full pretrained candidate is the official speech
[Emformer](https://arxiv.org/abs/2010.10759) encoder from the
[torchaudio2.8 streaming bundle](https://docs.pytorch.org/audio/2.8/tutorials/online_asr_tutorial.html),
with fresh character CTC and activity heads. It retains the full pretrained
encoder, unlike the narrow CNN-kernel control.63,636,510parameters versus2.07M
custom scratch; no initialization-only conclusion across those architectures.
Global centered spectral frames wait for real12.5ms right samples.160ms main
blocks plus40ms right blocks use cached attention; output grid40ms. End-of-input
tails are not padded into invented observations. Tests verify the official
spectrum, parallel/cached and train/eval parity, future replacement, gradients,
packet boundaries, bounded state and seek clock. A bounded full-encoder fit is
now running after the scratch job terminated; no useful quality established.

An acoustic-only CPU probe gaveP95 .1308s at240ms packets on30.72s while the
scratch GPU job continued; no warm queue,615,980retained float32elements. This is
not accuracy, thermal endurance, GPU capacity or full helper latency. Author
sections map to40ms frames with whole text and real right context; one train and
one dev crop fail tail/CTC feasibility. Shared eligible data and declared
full-prefix versus no-grad-priming differences are needed for comparison. Real
CPU forward/backward was finite. A subsequent serialGPU six-update duplicated-
crop probe used1.50GB and~.56–.60s/optimizer step. The full fit starts from official
weights with fresh heads, encoderLR2e-5/head1e-3 and100stepwarmup. Its corpus omits
one train crop for real right context, retaining the same160dev identities as the
scratch fit. New trainer saves full source/data contracts, RNG/optimizer and
best-loss/extra best-CER diagnostics. No paid run occurred.

Historical MulJam train/dev/test were separated by artist ID and normalized name. The 50-song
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

The original MulJam plan called for scratch/pretrained at50and200songs with identical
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

Tracker recovery now runs a bounded periodic comparison even when the main
conditional path looks confident. Both local and global branches consume the
same four seconds of received observations and allow partial-line starts;
identical repeated passages remain ambiguous. This repairs a synthetic
perfect-character case that previously stuck on a wrong line. Paired same-weight
real-song runs still fail, so this is a logic repair, not acoustic progress.

Optional `replay.py --save-emissions` saves exact received probabilities, voice,
frame times and packet boundaries. `retrack.py` validates their hashes and reuses
the original acoustic/preprocessing costs and cold readiness, timing tracking
again. It produces a declared simulation of availability for tracker diagnosis,
not a fresh model/capture runtime. Default settings reproduce all 1,011 original
line decisions on the frozen Emformer1200 regression. No display gates relaxed.

The controlled scratch continuation keeps the parent7180 checkpoint immutable,
copies its model, AdamW moments and RNG into a separate output, and verifies
identical training/development rows. Its only intervention is lower declared
learning rates with cosine decay. Original architecture, objective, no-grad
history priming and data remain unchanged. This is own-scratch lineage, not a
speech-pretrained initialization or a data-scaling experiment. The original
trainer and its source hashes remain resumable.

The next paired data-input experiment uses exact original studio vocals already
co-packaged with MUSDB mixtures. Training PCM is a convex interpolation of the
vocal stem and original mixture; background gains0/.25/.5/1 cover each four-example
update and ramp to1 over1500updates. The remaining1500updates and every dev/live
input use full mixtures. Prefix and supervised section share the same scalar;
sample clocks and human text do not change. Parent7180 weights, AdamW moments,
example RNG, objective, architecture and LR schedule match the no-curriculum
control. This tests a training-input hypothesis, not data quantity or initialization.
No separation network or acoustic teacher generates its sources/labels.

New encoder contract coverage extends to80cached blocks/12.8s, beyond priming
and cache fill. On a frozen full-song dev replay,22Moss sections have identical
greedy frames to original8s-primed windows; small probability differences do not
support a cache mismatch there. That song contains only repeated ah-patterns,
so its section identities are intrinsically weak lexical evidence. Coarse author
section scores must remain separate from sung-line accuracy and acceptance.
