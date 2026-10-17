# Historical scratch plans and current execution pointer

Current2026-10-17T06:24Z: human-phone clean fit completed4000updates, but selected/
terminal received highlighting still fails. The only GPU job is now
`train_phone_background.py`,exec94254/PID17600, output
`results/nus-phone-background-scratch-v1`. Fresh matched input-only control with
708accepted human no-singing backgrounds. Exact commands, owned sources and next
diagnostics are in`docs/PROJECT_STATUS.md`; that is the current authority.
Below is preserved **historical** planning, not current job ownership or restart
instructions. Deadline remains2026-10-18T02:00Z; one heavy GPU job, no paid run.

Historical at2026-10-17T02:14Z: original scratch fit checkpointed7180; it remains
immutable and underfit. Full pretrained Emformer completed2000updates in1550s,
peak1.76GB; best devCER69.56%, last70.41%. This is not useful highlighting.
The LR control completed3000additional updates in1444.55s: devCER88.15→82.77%,
best observed82.12%, both latest and mean-loss-selected received replays0%correct
coverage/all42missed. Its outputs/source are immutable.
CPU replays/controls complete: best-CER1900 gives0.516%jam01
coverage/4.48%all-display precision; mean-loss800 gives0.405%/19.06%. Both
miss all42stable acquisitions. No paid compute needed; never overlap GPU jobs
or change the active contract's sources. Source/context checks and a paired studio
input curriculum now runs in`train_mel_curriculum.py` (only GPU job,exec40743/
PID10128), output`results/musdb-mel-studio-curriculum-v1`. Exact source clocks,
bit-exact mixture endpoint and real CPU optimizer preflight checked. SAME7180
parent as the LR control, same data/optimizer/RNG/LRs; initial dev metrics equal;
training accompaniment gains0/.25/.5/1 ramp to1 over1500of3000updates.
Validation/inference stay real mixtures. No new data, pretrained features or AI
transcripts. Long cached/parallel encoder contract now covers12.8s/80blocks.
See current PROJECT_STATUS.md for job ownership and exact commands; older details
below are preserved history, not restart authority.

The experimental capture/helper/extension path is implemented and controlled
Chromium real tabCapture passed, with actual model abstention recorded. Existing
cache mode remains separate. See`STREAMING_HELPER.md` and PROJECT_STATUS.md for
current jobs; the original run plan below is preserved history, not an instruction
to restart the stopped scratch attempts or run competing GPU jobs.

Historical raw-wave attempt: v1 externally stopped after the1000update checkpoint because its
development decodes remained empty and a500checkpoint diagnostic found almost
no audio dependence plus saturated GRU units. Keep all v1 files; `external-stop.json`
is authoritative for its terminal state, while the trainer's `run.json` still
says running. v2 uses the same data, architecture, optimizer and seed, changing
only the CTC blank-bias initialization to the training density estimate. Its
blank prior is.920283, still learnable, not a calibrated probability. Output
`results/musdb-scratch-pilot-v2`; eval/checkpoint250updates, same10k/3600s cap.
Do not interpret the lower initial loss as success. Diagnose acoustic dependence
and held-out text, then actual highlighting. No series of small blind variations.

Subsequent evidence: v2stopped at500with the same empty-decoding failure; matched
CNN-pretrained500update control also completed with100%devCER, but somewhat more
audio dependence. These are short optimization/initialization diagnostics, not
full-encoder convergence results. Keep every source/checkpoint/receipt.

Original primary job:`results/musdb-mel-scratch-pilot-v1`,architecture`mel`, all
learned weights fresh. Fixed spectral frontend/residual CNN/threeuniGRUs has2.07M
parameters. Same74song data, loss, seed, optimizer and empiricalblankbias;10k/
3600scap, eval250, microbatch4. No warmstart from the four-section capacity probe.
That CPU probe showed learning but is not generalization evidence. Candidate
runtime measuredP95CPU5.94ms/GPU3.41ms; no cloud needed. Check1000/2000development
and acoustic dependence before extending. A stop-request.json in the run output
requests a cooperative latest-state checkpoint; it does not pause the thread Goal.

Secondary full pretrained-encoder candidate is now prepared in
`emformer_model.py`: official LibriSpeech Emformer encoder, fresh character CTC
and activity heads,63.64Mparameters. This is distinct from the narrow matched
CNN-kernel control and changes architecture/capacity/context versus2.07Mscratch.
CPU acousticP95 .1308s fits240ms cadence in a30.72s short probe; no tracker/capture
cost included. At this preparation stage no GPU fine-tuning had started. Local
assets307.1MB are hashed and ignored; current execution status is above.

Its `emformer_supervision.py` preserves global160ms block phase, at most8s prefix,
whole author text, real right context and40ms output frames. One crop per source
split is ineligible (train tail lacks context, dev text exceeds CTC capacity);
use a common eligible pool for a controlled comparison. Nearest-frame activity
proxy remains weak. Parallel encoder backprop includes prefix gradients, unlike
the scratch no-grad prime; declare/match this when interpreting results. A real
CPU forward/backward passed without optimizer updates. After the current fit is
terminal, the plan was to measure GPU training memory/runtime and integrate
bounded/resumable fine-tuning; that work is now implemented as recorded above.
Do not run a second heavy GPU job or claim useful accuracy from the probe.

Start after the owner's positive report for all12prepared MUSDB checks. Keep
that report at its exact source/check hashes; no per-field exported verdicts,
whole-song certification or exact sung boundaries are inferred.

- Corpus:`results/musdb-corpus-v1`,74training songs/50artists,16development songs/
  10artists. 1,254text sections/2.48h plus635gap sections for training. Mixtures
  only as input. Original studio-vocal energy supplies explicitly weak activity
  targets, separately ablatable. Official test payloads/references remain sealed.
- Original candidate: incremental5.53M CNN/threeuniGRU, all learned acoustic weights fresh,
  character CTC plus.1activity loss. Up to8s no-grad causal priming,0dropout,
  fixed PCM scale/per-frame LayerNorm, AdamW(.0002CNN/.001heads,.01decay),
  clip gradient norm5, microbatch accumulation4, seed0. CPU4threads/FP32/TF32off.
- First bounded fit:10,000updates, evaluate/checkpoint every500updates. Maximum
  cumulative fitting wall time3600s for first invocation; stop/checkpoint at the
  earlier work deadline/free-space guard. Resume only same source/data/options;
  later cumulative cap may be increased within this work period after diagnosis.
  Output:`results/musdb-scratch-pilot-v1`. Actual throughput/exposure to be measured;
  capacity probe is not an epoch-duration or quality forecast. No paid run needed.
- Development uses fixed160evenly spaced sections. Checkpoints currently select
  mean dev training loss; it is a diagnostic selector, **not feature acceptance**.
  Compare dev text CER separately from gap loss. Blank collapse, nonfinite losses,
  source errors or train/dev divergence trigger diagnosis, not repeated blind fits.
- After establishing useful convergence, compare same incremental architecture
  with cached speech CNN kernels, all other learned weights fresh, same splits/
  objective/optimizer/priming/exposure. This isolates CNN initialization only.
  A full pretrained encoder is a separate capacity/architecture comparison; prior
  wav2vec2/MMS/singing-CTC failures remain archived relevant baselines.
- Nested25/50/74song training subsets are supported by`--song-limit`. Freeze model/
  tracker and compare held-out development highlighting at common display
  precision/latency before interpreting data scaling. Fixed updates and matched
  exposure/convergence answer different questions; report both. DALI expansion
  toward roughly200songs follows access and source audit, not a presumed benefit.
- Replay receives plain lyrics and audio packets only. Reuse availability-aware
  interval scoring and strongest NUS weighted-forward regression receipts. Measure
  first-listen coverage, all-display precision including gaps, backlog, abstention,
  missed lines, drift, seeks/repeats/recovery. Coarse MUSDB sections are **not sung-
  boundary highlighting gold**. Training loss/offline alignment cannot pass gates.

One agent/one heavy GPU job. Deadline remains2026-10-18T02:00Z. Preserve all
attempts/checkpoints; no rollout, upload or push authorized. Any paid cloud run
still requires a concrete maximum-charge plan and owner approval first.
