# Bounded direct audio/text matching pilot

Decision recorded 2026-10-17, after the full-encoder, onset-augmentation and
20-versus-73-song received reviews. See the generated
[family comparison](../evidence/2026-10-17/received-family-review-v1.md).
The recent models have isolated gains at high precision, but no dependable
replacement for the older NUS baseline. Another transition or loss-coefficient
sweep is not justified. Eight-second state priming matches continuous state on
the tested development clips, so a state rewrite has no measured basis there.

The uncertainty is whether directly learning audio/text compatibility from real
mixtures is more productive than learning a categorical phone recognizer and
then forcing a full pronunciation path. Contrastive audio/lyrics alignment is a
published alternative, but its reported results use offline decoding and much
larger datasets. Its success cannot be assumed for our streaming pilot.
Sources: [Durand et al., 2023](https://arxiv.org/abs/2306.07744),
[Kick et al., 2024](https://tik-db.ee.ethz.ch/file/45c7793c1a3a476d56f784f74d668d74/).
This implementation is an adaptation, not a reproduction of either paper.

## Training and streaming contract

- All553442 learned parameters start fresh. Eight spectral convolution blocks
  with frequency reduction and causal cached tails produce normalized64D audio
  embeddings. Frame-only group normalization avoids future/chunk statistics.
  The receptive field is1.225s of current/past audio; no future audio context.
  Hann/FFT/mel processing uses fixed constants. No GRU, pretrained encoder,
  categorical phone head, CTC blank or own phone-model continuation.
- A small fresh text encoder maps canonical five-phone contexts to the same
  space. Supplied lyrics are available in full; their text context may include
  future words. Pronunciations are linguistic conversions of human words,
  not model transcripts or human phone-time labels.
- Use the existing73eligible MUSDB training songs, same artist-disjoint
  development split and scoped owner review. Full mixtures only for training.
  Positives maximize their best cosine match somewhere inside their original
  author section; no exact individual token time is fabricated. Wrong contexts
  from other sections of the same song and the wider training corpus provide
  negatives, excluding actual positive contexts. This reduces timbre shortcuts.
- Three text sections and one author gap per update. Matching uses squared
  cosine targets1for present and0for absent contexts, plus0.1weak activity BCE
  from screened original-vocal interiors. Coarse labels can still omit or
  mispronounce sung content; negative labels are not newly human-certified.
- Keep the160section frozen dev source; use64fixed evenly spaced sections for
  the initial review. Measure within-section positive/negative discrimination,
  same-central-phone/different-context discrimination and weak activity errors.
  These are diagnostics, not line highlighting. Test payloads remain unopened.

## Decision and stopping point

One seed, planned2000updates, AdamW0.001/warmup50/cosine schedule, first review
at500updates, at most2400local seconds per invocation. Retain original sources,
row manifests, checkpoints/optimizer/RNG, draw ledger and source hashes. No paid
compute or new acquisition. CPU preflight has finite gradients; three tests
verify arbitrary packets, future-prefix invariance, finite priming and loss/query
semantics. Synthetic cached CPU encoder RTF0.0169/P95packet4.49ms excludes text
matching, tracking, startup/browser/capture; it is not end-to-end latency.

Continue toward2000only if the development evidence shows useful emerging
discrimination: approximately0.05AUC improvement from initialization, with
same-central-phone discrimination above chance and no unexplained collapse.
Inspect actual scores/curves rather than treating the numerical screen as proof.
If training fits but development does not, diagnose data/generalization before
another architecture or tracker run. If both fail, check supervision and loss
behavior before increasing compute. Do not infer a scaling law from this pilot.

Only a model with held-out matching signal warrants received highlighting replay.
The proposed decoder then scores text-position-specific embeddings against each
received frame. A bounded online sequence matcher must preserve repeated lyric
occurrences, use received activity for gaps and abstain on ambiguous positions.
Global prefix matching can recover lost position; seeking clears audio/matcher
state and requires reacquisition. No full-song future alignment or forced start
at the first lyric after a seek. This decoder is still to be implemented/tested;
its received accuracy, backlog, missed lines, drift and recovery must beat or
improve a useful tradeoff against the strongest archived baseline. A fixed
filter diagnostic is not a calibrated deployment confidence threshold.

## Completed first review and one diagnosed control

The original pilot stopped500in101.15s/114.9MB. Development query AUC rose
.5123→.5954, but this did not establish audio matching: trained whole-section
retrieval and same-recording wrong-audio retrieval had identical development
rankings (33.3%top1,33.95%uniform chance over this sparse diagnostic candidate
set). Training retrieval likewise9.375%for both correct/wrong audio. The
text-frequency/recording shortcut diagnosis is supported; its exact optimization
cause is not isolated. Do not continue this run or build its decoder on AUC alone.

A two-section training-only sanity check with the exact same architecture/MSE
and balanced exclusive queries reached loss.0285/100%query-to-audio preference
at75updates. This establishes ability to memorize a contrasting pair, not correct
labels/generalization. All original runs/checkpoints remain unchanged.

One new bounded control uses the same fresh architecture/MSE but paired
supervision: each canonical context exclusive to one of two nonoverlapping
lexical sections is positive on its own audio and negative on the other audio,
within the same recording. A text-only constant cannot drive its matching loss
below.5. Sample eligible songs uniformly, then pairs; actual eligibility/exposure
must be reported rather than calling every source song trained. Activity BCE
averages text-pair and screened-gap terms equally. Sampling and activity balance
also change, so this is a supervision-design control, not a pure loss-only claim.

Review500updates under the same2000schedule; no coefficient/architecture sweep.
Require held-out audio dependence, not just a falling paired loss or the ability
to memorize training audio. Re-run the correct/wrong-audio probe with identical
full development candidate texts for original and paired checkpoints. Only
evidence of meaningful audio-dependent retrieval warrants further training or
decoder implementation. If this control fails, hold this family pending a new
data/supervision diagnosis rather than another small variation. Test stays sealed.
