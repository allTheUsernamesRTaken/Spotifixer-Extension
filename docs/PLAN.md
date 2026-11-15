# Plan: streaming lyric alignment

Written 2026-11-14. Work through the phases in order. Each phase has an exit
condition; report to the owner when it is met.

## Approach

Two parts, which is the standard design for lyric alignment:

1. **Acoustic model.** A causal (streaming) network that reads audio and outputs,
   for each short frame, a probability over characters. Trained with CTC loss on
   DALI lyric lines and their audio. Starting model: the torchaudio streaming
   Emformer (about 63M parameters) with a character CTC head.
2. **Tracker.** An online forced aligner that takes those frame probabilities and
   the known lyric text and follows the position in the lyrics as audio arrives.
   The existing tracker and its scoring code are reusable.

Two initializations are compared on identical data and evaluation: the encoder
pretrained on LibriSpeech speech, and the same encoder trained from scratch. The
pretrained arm goes first because it gives a signal fastest. Published lyric
aligners train from scratch on roughly all of DALI, so the scratch arm is only
meaningful at full data scale.

## Phase 0: data

- Download audio for all train and dev candidates in the existing partition file,
  slowly and resumably. Expect some YouTube videos to be gone. Record which songs
  were obtained in one manifest. Do not open the test split.
- Convert to 16 kHz mono FLAC. Expect roughly 15 to 20 GB for the full set.
- Build line-level training examples: an audio window and its lyric text.
- Training may begin once about 1,000 train songs are available; downloading
  continues in the background.

Exit: a manifest with song counts and total hours per split, and a note on how
many videos were unavailable.

## Phase 1: training pipeline

- Build `ml/` as described in `AGENTS.md`.
- Overfit check: both arms must drive character error rate near zero on a handful
  of lines. The first tiny fit on 2026-11-14 had the pretrained arm at 12% CER and
  the scratch arm at 98% after 400 updates. Scratch failing to memorize eight lines
  points at optimization, so try a learning-rate sweep, a longer warmup, and check
  input normalization before anything else.
- Throughput check on real audio: measure examples per second and GPU utilization,
  and where the time goes (data loading, padding, model compute, evaluation,
  checkpoint I/O). Fix the largest cost before long runs.
- Fix the dev cohort (the dev songs actually obtained) before comparing any runs.

Exit: both arms pass the overfit check, and a measured time per epoch on real data.

## Phase 2: baseline runs on full data

- Pretrained arm: fine-tune on all available train songs until dev loss plateaus.
- Scratch arm: same data and evaluation, with its own tuned learning rate and
  schedule.
- Metrics on the full dev set at regular intervals: CTC loss, character error
  rate, and offline line-start error from forced alignment against DALI times.

Exit: learning curves for both arms and two rows in `docs/RESULTS.md`.

## Phase 3: streaming evaluation

- Run the better model through the online tracker on the dev songs, fed audio in
  real-time order.
- Metrics: fraction of sung time on the correct line (coverage), fraction of
  displayed time that is correct (precision), delay at line changes, recovery
  after a seek, and real-time factor on the owner's laptop.
- Compare with the NUS streaming baseline on the same songs.

Exit: a streaming row in `docs/RESULTS.md` and a short list of the main failure
types with example songs.

## Phase 4: data scaling study

- Train the pretrained arm on nested subsets (for example 50, 200, 1,000 songs and
  all), same config, and plot dev metrics against training hours. Repeat for the
  scratch arm if compute allows.

Exit: one plot that shows whether more data is still helping.

## Phase 5: improve, then ship

Pick changes from what Phase 3 showed, one at a time. Candidates: a vocal
separation front end, phoneme instead of character targets, more lookahead,
tracker changes for repeated choruses and instrumental gaps.

Then export the best model, run it in the local helper, connect it to the
extension's existing live path, and measure it end to end in the browser.

Final report: the sealed DALI test split, plus JamendoLyrics for numbers that can
be compared with published work. Note which Jamendo songs were inspected earlier.

## Known pitfalls

Check each of these while building Phase 1 and 2; they are cheaper to avoid than
to diagnose later.

- **Dropout is switched off.** The old Emformer wrapper sets every dropout to zero.
  Standard training keeps dropout (around 0.1) plus SpecAugment, and uses eval
  mode only for inference. Restore it, especially for the scratch arm.
- **The model never sees non-singing audio.** Training only on sung lines means it
  never learns to output nothing, so the tracker will advance through intros and
  solos. Include windows from long gaps between lines with an empty target (CTC
  accepts a zero-length target). The gap labels are noisy; that is acceptable.
- **One isolated line per example is inefficient and unlike inference.** Prefer
  windows of 10 to 20 seconds containing several consecutive lines with their text
  joined, so training audio looks like the continuous audio seen live.
- **The scratch arm needs its own hyperparameters.** Training from scratch usually
  wants a larger effective batch, a higher peak learning rate and a much longer
  warmup than fine-tuning. Do not reuse the fine-tuning settings and call it a
  fair comparison.
- **The encoder does not have to be a streaming architecture.** A stronger
  pretrained speech encoder (wav2vec2, HuBERT or MMS with a CTC head), fine-tuned
  on DALI and re-run on the last few seconds of audio every second, is a valid
  Phase 5 candidate. Only the tracker has to be online.

## If live sync still falls short

Agree a fallback with the owner before building it. Options: a few seconds of
display delay to give the model lookahead, or sharing cached timestamps across
users so only the first listener of a song sees plain lyrics.
