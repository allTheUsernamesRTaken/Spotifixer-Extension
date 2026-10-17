# Historical checkpoint preserved at 2026-10-17T02:02Z

Historical state and commands only. See PROJECT_STATUS.md for current jobs and
authority; do not execute this checkpoint's next actions as current instructions.

Updated 2026-10-17T01:48Z. **Feature incomplete; scratch continuation running; pretrained pilot complete.**
Starting checkpoint: `2d7b623`. This chat's native Goal is ACTIVE; the previous
chat remains paused. Current authority is [AGENTS.md](../AGENTS.md).

- Deadline: **October 17, 2026, 22:00 Toronto = October 18 02:00Z
  (1792288800)**. Preserve a resumable checkpoint then; unfinished is not success.
- One agent and one heavy GPU job. Old storage caps removed. No paid run, external
  upload, push or rollout authorized. Cloud needs an approved concrete maximum
  charge and total ceiling before its first paid run. **Laptop sufficient now.**
- Scratch is primary; pretrained comparison remains required. Fresh learned
  weights allow fixed signal processing and documented initial biases. Prior
  poor model results do not establish that scratch must win.
- Historical closure/evidence: [closed SOFA period](PROJECT_STATUS_20261016_SOFA_CLOSED.md)
  and [detailed pilot checkpoint](PROJECT_STATUS_20261017_0020.md).
  Those are historical records, not current experiment commands.

## Current data

Human-origin MUSDB18 coarse sections are primary while the owner requests DALI
access. Source annotations have author-transcribed words and 3–12s sections;
they **do not provide exact sung-line starts/ends**. The original studio vocal
stem supplies an optional, explicitly weak energy/activity target; mixtures are
the inference input. No teacher generates these words.

- Frozen corpus: `experiments/streaming-pilot/results/musdb-corpus-v1`.
  **74 train songs / 50 artists**, 16 development songs / 10 artists;
  4.643h whole training music, **2.480h transcribed vocal sections**,
  1,254 text + 635 gap crops. Ambiguous/competing text and overlapping gaps rejected.
- Artist split fixed before reading labels. Official test audio payloads stay
  zipped/unopened; no test lyric/word references downloaded. Normalized aliases
  excluded; unknown aliases remain a limitation.
- Owner approved all **12 prepared checks across six recordings**, reporting no
  issues. Fixed artist-name hashing and representative words/gap sections;
  neither the first 12 entries nor uniform random segment sampling. Actual chat
  report: [receipt](evidence/2026-10-16/musdb-owner-spotcheck-v1.json), bound to
  unchanged source hashes. No fabricated per-field verdicts, exact boundaries or
  whole-corpus certification. Do not request this review/export again.
- Public audio archive MD5 verified; archive SHA256
  `2765dd51fed264bbe2dac5c382f7120b7cf1932698fc67d100aa0f3811479152`.
  Corpus manifest SHA256
  `3eac357f6681b57adc53a3dddad1356654033454f6ba057e5d16a4382f7a9b7e`.
  Source/audio/weights/results ignored; about 22.9GiB free at 00:19Z.
- Original MulJam 200-song weak pilot is preserved, with wrong-word/language
  examples quarantined after owner review; not main supervision. Three inspected
  linked metal karaoke songs remain regression data. Four exact paired English
  UltraStar songs are a tiny supplement; two mismatched packages rejected and
  Jonathan Coulton reserved before payload reads.
- DALI restricted v2 access pending owner action; no files acquired. See
  [source provenance and scale estimates](research/HUMAN_TIMED_SOURCES.md) and
  [request wording](research/DALI_ACCESS_REQUEST.md). Do not collect thousands
  before the pilot establishes useful learning/data scaling.

## Models and evidence

Original recomputed-window `model.py`, weights and receipts remain unchanged.
Incremental raw-wave CNN/GRU uses per-frame normalization and bounded cached
tails/GRU state; this changes training behavior, not an equivalent optimization.

- Raw scratch v1 stopped after saved 1000: empty dev text, near-identical real/
  silent predictions (~1.5e-8), saturated recurrent activations and weak CNN
  gradients. Targeted blank-initialization v2 stopped after 500: same failure.
  Their `external-stop.json` files are terminal authority; original run metadata
  still says running. [Diagnosis](evidence/2026-10-16/ctc-learning-diagnosis-v1.json).
- Matched **500-update CNN-pretrained control complete**, same data/loss/
  architecture/optimizer/seed/exposure as scratch v2. Dev CER 100%; slightly more
  audio dependence, still empty text. Only speech CNN kernels transfer; this
  is **not full pretrained-encoder fine-tuning or a convergence-limit result**.
  [Receipt](evidence/2026-10-16/cnn-initialization-control-v1.json).
- Current scratch candidate: `mel_model.py`, **2,068,766 parameters**. Fixed
  Hann/rFFT/80 mel bands + energy, four residual causal convolutions, three
  unidirectional 256-unit GRUs, character CTC and activity heads. All learned
  weights fresh. Same 20ms frame grid / 25ms analysis window, cached state.
  Architecture AND capacity differ from raw CNN; not an initialization ablation.
- Four exposed training-section capacity probe: CER 100%→46.43% after 200 CPU
  updates. **Memorization only**, not generalization. Random-weight runtime on
  30.72s: acoustic P95 CPU 5.94ms / GPU 3.41ms, zero warm backlog, 9,128 cached
  float32 elements. Capture/tracker/transport and endurance excluded.
  [Receipt](evidence/2026-10-16/mel-scratch-runtime-v1.json).
- Full spectral fit: dev greedy CER 100% through 2250, **93.71% at 2500**.
  89.77% at4000and99.58% at4250; early learning remains poor and oscillates.
  At1750, fixed eight-text controls gave train/
  dev correct-text CTC 3.20/3.72; oracle original-vocal inputs 3.14/3.11,
  reset-mixture 3.16/3.89. No large history-reset benefit. Audio/target reversal
  interaction is weak (train .004 / dev .038); diagnostic, not accuracy.
  **Terminal time-limit checkpoint7180**, exec45864 exited0/PID30820 gone.
  Last evaluated7000devCER87.72%; best observed6500CER85.56%. Saved optimizer,
  RNG, source and weights. Elapsed3905.84s exceeded its3600s requested cap; old
  trainer does not distinguish the time/storage/deadline guard in metadata.
  Do not claim exact cap enforcement, useful convergence or feature success.
- First complete jam01 received replay, frozen **1500 checkpoint**, complete:
  **0% coverage, 100% sung abstention, all 42 lines missed**, precision undefined
  because nothing displayed. CPU service P95 104.7ms, zero backlog, RTF .344.
  Concurrent GPU fit/CPU diagnosis; not an isolated speed comparison. Output:
  `results/mel-jam01-replay-v1`; references read only after predictions frozen.
  Do not relax display thresholds to hide acoustic failure.
  [Frozen result and controls](evidence/2026-10-16/mel-firstlisten-failure-v1.json).
- Secondary full pretrained encoder prepared: **63,636,510-parameter Emformer**
  with fresh character CTC/activity heads. Official speech weights/statistics
  downloaded (307.1MB), hashed and ignored. Encoder uses cached160ms main blocks,
  40ms right blocks,40ms output frames; centered spectrum waits for12.5ms real
  right samples, no chunk-end reflection or final future padding. CPU acoustic
  P95 **130.8ms**, zero warm queue on30.72s/240ms packets;615,980 cached elements.
  Concurrent with primary GPU training; excludes tracker/capture/transport.
  Parallel/cached, train/eval, official-spectrum, future/chunk/seek/gradient
  contracts pass. Real train-section CPU CTC/activity forward/backward is finite;
  Initial contract receipt predates fine-tuning.73train songs/1,888crops
  and16dev/463crops eligible: one source-train tail lacks real right context;
  one development transcript exceeds available40ms CTC frames. Do not hide this
  data difference. [Receipt](evidence/2026-10-16/emformer-streaming-contract-v1.json).
- Serial GPU training probe COMPLETE: six updates on one duplicated real crop,
  microbatch4, median.560/.598s per optimizer step,1,499,388,928Bpeak allocation.
  Memory/throughput only; **full fit starts from official weights, not this probe**.
- Full pretrained Emformer pilot complete: same160dev section identities,1,888eligible
  training crops (one removed),50train artists. Different capacity/context/grid/
  prefix gradients and encoderLR from scratch; not a pure initialization ablation.
  Terminal2,000updates in1,550.24s; best devCER69.56% at1,900, last70.41%.
  PeakGPU1,761,412,608B. Not useful highlighting. AdamW encoder2e-5/heads1e-3,100update warmup,
  microbatch4, CTC+.1weakactivity, best dev-loss and extra best-CER diagnostics.
- Frozen scratch replay5000:0%coverage, all42lines missed/100%sung abstention.
  Terminal7180replay:0%coverage/0%display precision,1.208sincorrect display,
  99.50%sung abstention, all42lines missed. CPU serviceP95 .1058s, no queue.
  [Integration, replays and fit receipts](evidence/2026-10-16/live-stream-integration-v1.json).
- Tracker repair: confident wrong local paths previously prevented reacquisition.
  Periodic same-window local/global comparison and partial-line seek priors now
  recover in a perfect-character synthetic control (old0/new1 recovery at4.08s).
  Same-weight real-song pairs still have0%coverage (scratch7180/pretrained600).
  New pretrained1200received replay reaches only **0.397%coverage/17.66%all-display
  precision**,98.69%sung abstention, all42lines unacquired. Best local position
  never passes line4; greedy observations are97.66%blank frames and fragments.
  Display gates unchanged; conditional mass is not calibrated correctness.
  CPU serviceP95 .1749s, cold maximum queue2.017s, warm P95queue0.
  Optional received-emission snapshots permit diagnosis without repeated model
  inference. Default retracking preserves all1011line-index decisions; reused
  acoustic costs plus freshly timed tracking are explicitly simulated availability.
  **29focused CPU tests pass**. [Repair and paired receipts](evidence/2026-10-16/tracker-recovery-and-continuation-v1.json).
- `continue_mel.py` runs an own-scratch7180 continuation, preserving original
  sources/outputs, all data/objective/priming, AdamW moments and RNG. Only the LR
  policy changes: frontend1e-4/head2e-4, cosine to one tenth over3000additional
  updates;2400s/deadline/storage/stop guards. Real CPU preflight confirms unchanged
  1889train/160dev rows and optimizer moments. Initial unchanged-parent devCER
  **88.15%**, mean loss2.17078. GPU is owned only by this continuation.
  Fixed16text/16gap per split CPU parent diagnosis complete: trainingCER89.49%,
  dev85.33%; real/reversed textCTC3.085/3.012(train),2.944/3.066(dev), versus
  silence6.021/5.396. It distinguishes sound from silence but weakly learns words;
  this is not simply overfitting held-out artists. Output`results/mel-learning-terminal-v1`.
- Strongest older NUS weighted-forward v10: five exposed-regression coverages
  53.10/69.08/80.93/68.06/73.10%; all-display precision
  55.51/65.99/68.04/59.26/58.91%. Still fails gates; 35.4–56.4s false gap display.
  [Frozen rescore](evidence/2026-10-16/weighted-forward-all-display-v1.json).
  Historical runtimes are not fresh measurements; no old predictions modified.

## Implementation and verification

Received replay snapshots checkpoints, supports CPU and exact final partial
packets, and defaults causal model release delay to zero. Five prepared regression
audio/plain-text inputs use independent received-block resampling; no reference
payloads entered preparation. PCM16 rounding differs by up to one LSB from the
archived float NUS input; declared in `results/regression-input-v1/manifest.json`.

Experimental `stream_session.py` maps cached acoustic/tracker state to the song
clock. Explicit seeks, pause/resume, dropped packets and clock discontinuities
reset both states and clear display; repeated text reacquires with a global prior,
not timestamp guesses. Duplicate/old packets reject before mutation. Predictions
expire after two missed 240ms packets; processing errors clear state. Four tests
with the real spectral model pass (including injected display/error states for
lifecycle checks). Now connected to an **explicit experimental** local CPU helper
and extension checkbox; default completed-recording cache remains separate.
Existing42 focused tests passed; eight session/encoder tests passed together,
plus two new supervision tests. The same session boundary supports either model.

Controlled Chromium test passed actual tabCapture→240msPCM→authenticated loopback
HTTP→CPU model/tracker→background/content. Pause, seek/resume, metadata track
change and stop clear state; captured audio/actual responses/source snapshots/
screenshots persist at`results/live-capture-e2e-v4`.13packets,0nonabstaining
predictions. Metadata change reuses the same exposed CSD fixture audio; **not
Spotify catalog playback or highlighting accuracy**. Injected-envelope tests
separately verify visible nonempty rendering/expiry. v1test used wrong CDP scope
and failed before capture; preserved. v2/v3/v4passed after harness correction.
Full extension suite93passed/3opt-in skipped(96total); explicit capture test
separately passed. Python HTTP/model tests4passed; existing cache helper12passed;
replay contracts3passed. Model-source replacement during loading is now tested.
Popup screenshot visually inspected; plaintext/experimental/cache modes distinct.

No useful quality promotion or public rollout. Existing completed-recording cache
and provider timestamps remain separately usable. Local instructions:
[STREAMING_HELPER.md](../experiments/streaming-pilot/STREAMING_HELPER.md).
Model design and limits: [DESIGN.md](../experiments/streaming-pilot/DESIGN.md).

## Owned jobs and next actions

Only live heavy GPU job: **PID35004 / exec79851** (wrapper11556), output
`experiments/streaming-pilot/results/musdb-mel-continuation-v1`.
Command (separate option/value tokens):

```
experiments/lyrics-alignment/.venv/Scripts/python.exe -X utf8 experiments/streaming-pilot/continue_mel.py
--parent experiments/streaming-pilot/results/musdb-mel-scratch-pilot-v1/latest.pt
--review docs/evidence/2026-10-16/musdb-owner-spotcheck-v1.json
--output experiments/streaming-pilot/results/musdb-mel-continuation-v1
--steps 3000 --eval-every 250 --max-seconds 2400 --deadline 1792288800
```

Resume requires exact frozen source/data/options, optimizer and RNG. Preserve
the source list in its run contract, including `continue_mel.py` and `train.py`.
Cooperative stop: write `stop-request.json` inside this output; it saves latest
state and terminal reason. This does not pause the Goal. Old scratch training,
pretrained exec98079/PID33476 and GPU probe exec6172 are terminal; exit0 verified.

CPU best-CER1900 replay **exec75499/PID40264**, output
`results/emformer-jam01-replay-bestcer-v1`, receives plain lyrics/packets only.
Score exposed jam01 references only after its log completes. CPU learning probe
**exec9935**,`results/emformer-learning-bestcer-v1`, compares fixed16text sections
per split to silence/reversal (no updates or test inputs). Parent scratch CPU
diagnosis exec54569 and all preceding paired replays are complete. Experimental
browser helper stopped and capture released. About18.5GiB free at01:47Z.

Continue scratch optimization, comparing unchanged parent and later dev curves,
then actual first-listen precision/coverage. Do not mistake lower CTC for success.
Dev mean-loss selection favors early empty models; report that selection and
the separately declared best-CER checkpoint, not a silent selector change.
No display threshold sweep justified by weak words/position. Diagnose before
extending; no blind architecture/blank-bias variations. Scaling at nested25/50/74
songs and useful converged scratch/full-pretrained comparisons remain unfinished.
The full encoder has40ms frames, real right context, more capacity and prefix
gradients; the matched CNN-only initialization control remains separate. No
initialization-only conclusion across different architectures. No paid run needed.

Capture/session/prediction/highlighting now has explicit experimental mode and
stale-generation guards. Further quality verification must cover repeats,
silence and confidence fallback. Preserve first-listen, intentional playback delay
and completed-recording cache as separate modes. Coarse MUSDB sections do not
supply sung-line gold; current scoring uses exposed reviewed regression references.

Listening servers remain on 8794 (exec29359/PID10508, wrapper21556), 8795
(exec30536/PID37768, wrapper24024) and 8796 (exec6349). New source audit:
[http://127.0.0.1:8796/](http://127.0.0.1:8796/). Preserve exports and progress.
