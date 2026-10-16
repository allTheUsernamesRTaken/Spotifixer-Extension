# Streaming pilot

The initial custom model uses the cached LibriSpeech wav2vec 2.0 convolutional
front end, a learned projection, three unidirectional GRU layers, a character CTC
head and a separate singing head. The matched scratch model has the same
architecture and randomly initialized front end. This comparison measures
**pretrained convolutional initialization**, not the value of a full pretrained
Transformer. Neither approach is required to win. Full pretrained encoders are
a subsequent option if diagnosis shows this limited initialization is inadequate.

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

Current labels are unreviewed MulJam model text/times. Existing NUS CTMs are an
independent timing source for triage, not ground truth. The audit explicitly
records zero listening reviews until a person listens and supplies judgments.
Three short listening spot checks are the first human task. They can identify
bad words/boundaries without requiring the owner to annotate six whole songs.
The quick tool makes no whole-song edition, gap or exact-boundary certification;
the detailed tool supports that later if needed. A fully positive spot check can
permit a bounded **weak-label** pilot; disagreements require supervision repair
and another check. It never changes unreviewed songs into human ground truth.
Shape/gradient/overfit smoke tests can run while review is pending. Do not claim
a useful model from labels or training loss without highlighting evaluation.

After audit repair, compare scratch/pretrained at 50 and 200 songs with identical
examples, model size, optimizer candidates, seeds, update counts, stopping rules
and tracker. Report exposure and compute; a small run does not establish scratch
scalability. Keep label repairs as a separate ablation. Select model checkpoints
on dev only, then compare coverage versus **all-displayed-time precision** against
the original NUS weighted forward baseline. Include startup/backlog, abstention,
missed lines, drift, long gaps, repeats and seek recovery. Preserve existing
evaluation denominators and gates; no training loss/offline-only success claim.

Public data sources: [MulJam v2](https://github.com/zhuole1025/LyricWhiz),
[MTG metadata and per-track audio terms](https://github.com/MTG/mtg-jamendo-dataset#license).
Metadata is CC BY-NC-SA 4.0; individual audio attributions remain attached to each
recording. This pilot is local noncommercial research. No public rollout or
external upload is authorized. Cached speech checkpoint provenance is retained
in the existing project assets; no new model download is needed for this design.
