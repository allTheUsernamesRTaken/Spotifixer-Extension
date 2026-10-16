# Streaming pilot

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

Every 240 ms the model recomputes an at-most-eight-second **received** window.
Group normalization sees that window, so this is bounded-window streaming, not
sample-causal computation. Emissions are released once their full 25 ms receptive
field plus 240 ms context has arrived. The replay charges actual preprocessing,
inference, tracking, startup and accumulated queue time before display. No final
recording normalization, vocal stem or target timing may be supplied to it.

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
