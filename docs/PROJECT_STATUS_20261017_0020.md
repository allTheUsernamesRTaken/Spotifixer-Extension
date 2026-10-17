# Historical pilot checkpoint (captured 2026-10-17T00:20Z)

This is preserved history. Use PROJECT_STATUS.md and AGENTS.md for current jobs,
authority and next actions; do not execute old commands as current instructions.

# Spotifixer current work period

Updated 2026-10-17T00:20Z. **Feature incomplete; spectral scratch fit running.**
Starting commit`2d7b623`; previous chat remains paused. This chat's separate Goal
is **ACTIVE**, verified by`get_goal` after the owner's objective update. No token
budget is set. Preserve the recorded work-period deadline below.

- Deadline unchanged: **October17,2026,22:00 America/Toronto =
  2026-10-18T02:00:00Z (1792288800)**. Checkpoint unfinished work then.
- Current owner direction is in AGENTS.md. One agent/one heavy GPU job. Old
  storage caps removed; local first. Paid cloud needs approved plan/max charge/
  total ceiling. No paid run, external upload, push or rollout authorized/used.
- Latest steering prioritizes human-authored/corrected timed lyrics. YouTube
  acquisition permitted; open-source-only data is not required for private work.
  Preserve source terms and recording identity. Do not resume SOFA variations.
- Owner now explicitly prefers scratch training after previous YOLO fine-tuning.
  All learned acoustic weights receive fresh initialization. Pretrained models are secondary
  comparisons; neither must win. AGENTS.md replaces the earlier primary
  fine-tuning recommendation. Prior full wav2vec2/MMS/singing-CTC failures are
  relevant; don't describe these cached backbones as untried or proven solutions.
- Exact previous closure: [SOFA archive](PROJECT_STATUS_20261016_SOFA_CLOSED.md).

## Data and decisions

- Acquired original weak pilot:200train/20dev distinct artists,19 official test
  artists reserved.50/200nested subsets. Source/selection/receipts/audio remain
  frozen in`experiments/streaming-pilot/results/pilot-v1/`. No test audio/text/
  timings consumed.220payloads/lyrics hashes, artist/name separation and zero
  exact audio duplicates checked. Transfer290,813,208audio+21,122,560header bytes.
- NUS/MulJam timing disagreement was frequent:884starts/972ends>.75s on74songs.
  These are model comparisons, not accuracy. Owner completed **three listening
  spot checks**: one extra word; one clip correct; one Spanish/non-English song
  labeled English. Original exported review preserved at`results/owner-review-v1/`.
  SHA256`5adea308f51061df735c5ed7ce1a2e5e2e17efac48b19cdbaf679efa91468345`.
  `exclusions.json` quarantines mj776/mj1031839 prospectively; no large fit ran.
- **MulJam is no longer the presumed primary supervision.** Do not proceed with
  its unverified200-song fit. Keep diagnostics as engineering evidence only.
- [Inspected human sources](research/HUMAN_TIMED_SOURCES.md): downloaded archived
  UltraStar notes:748charts,465explicitlyEnglish/281artist strings,2021latest
  commit,2.29MBtext archive. Individual manual provenance/recording match still
  unverified; none includes explicitYouTubeID. Second collection has12source
  URLs across29infofiles (some staging/non-English);160,870bytes. Three finished
  English charts now have audio from those exact linked videos: Bloodbound–Moria
  (Live), Brothers of Metal–Yggdrasil and Powerwolf–Demons are a girls best friend.
  Source media14,100,194bytes +16kPCM27,875,326bytes; about19.6GiB remains free.
  Frozen charts/audio/hashes at`results/human-review-v2/`. Owner now reports
  "i checked all 3 they seem good"; preserved separate verbal spot-check receipt
  `docs/evidence/2026-10-16/human-chart-owner-spotcheck-v1.json`. No per-clip/exact
  boundary judgments inferred; original preparation receipts remain unchanged.
  DALI v2 paper verified:7756songs/5913English,488.1h music/247.2h vocals across
  languages. Human karaoke plus automatic recording/global timing adjustment;
  local boundary/text errors remain. Official files require access approval
  (free noncommercial research/CC BY-NC-SA). Owner says they will request access;
  draft:`docs/research/DALI_ACCESS_REQUEST.md`. No DALI data acquired.
  Published counts are not current retrievable audio counts. Its105v1ground-truth
  songs verify global parameters, not every word. MUSDB18
  has45English songs with explicitly manually corrected word timestamps. HSD is
  Chinese/Japanese, not English. YouTube auto captions/auto sync are excluded.
- LRCLIB12-song availability probe stopped on the **first HTTP503**. This is an
  access gap, not zero lyric coverage. No retry storm. Production extension
  already fetches matched LRCLIB timestamps; no shipped files changed.
- Public paired-audio supplement:`results/cc-paired-v2`, official UltraStar
  songs/songs-stream commits pinned. Four English packages prepared:3train artists
  and1dev artist; two Silver Note entries rejected because streaming charts point
  to a different media filename. Both Jonathan Coulton songs reserved before
  opening their chart/license/audio payloads. Note text/times match co-packaged
  charts; no listening accuracy claimed. Raw licenses/hashes preserved; no model
  creates/adjusts timings. Acquisition44.7MB plus preserved23.2MB v1 attempt.
- **MUSDB18 source acquisition COMPLETE** while DALI access is pending. Official
  lyrics release explicitly documents author transcription and3–12s sections:
  96English training songs, not exact word boundaries. Downloaded74,010-byte
  training annotation archive matches official MD5. Current official audio record
  is public; HEAD200/4,684,228,845bytes verified (old SigSep access-note is stale).
  Official MD5 verified; archiveSHA256
  `2765dd51fed264bbe2dac5c382f7120b7cf1932698fc67d100aa0f3811479152`.
  Plan4.684GB archive +up to2GB train/dev decoded mixtures/original vocals; keep
  >=6GiB headroom. Official test audio stays zipped; no test lyric/word references
  downloaded. Educational/research terms recorded. Free space32.8GB before job.
- Exact MUSDB audit sample COMPLETE:`results/musdb-audit-v2`,6recordings/4train
  artists+2dev artists;161,385,006 ranged-download bytes, per-member ZIP CRCs,
  mixtures/original studio vocals/sections hashed. Original v1 syntax rejection
  preserved; parser now honors leading*ambiguity flags. Broader identity-only
  split:74train songs/50artists,16dev/10artists; normalized official-test artist
  aliases excluded before training labels.50test audio payloads remain unopened.
  Source author annotations give158usable diagnostic sections; exact sung word
  starts/ends are unknown, never fabricated from their coarse3–11second sections.
- Full MUSDB preparation COMPLETE:`results/musdb-corpus-v1`,4.608GB retained
  co-packaged source media+mixture/vocal PCM+sections.74train/50artists,16dev/
  10artists, source sample hashes preserved exactly. Train4.643h music/2.480h
  transcribed vocal sections,1,254text+635gap crops. Dev1.045h music/330text+134gap
  crops.354ambiguous/polyphonic/empty sections and4overlapping gaps rejected.
  Owner now reports all12checks seem good with0issues. Separate actual chat
  receipt:`docs/evidence/2026-10-16/musdb-owner-spotcheck-v1.json`; no per-field
  export judgments or exact sung boundaries inferred. Sampling used fixed hash
  selection of6artists then a words section+middle gap/later words, not first12
  corpus entries or uniform random segment sampling. DALI access still pending.

## Implemented and verified

- New5,524,766parameter acoustic prototype: speech-CNN initialization or matched
  scratch CNN, projection/threeuniGRUs/characterCTC/singing head. <=8s received
  windows,240ms packets/context. Head initializations identical; front ends differ.
- Stream shape/finite-gradient/future-replacement/exact-window-parity/reset
  contracts passed3tests. CTC tracker exhaustive paths, repeat ambiguity after
  seek, silence, lexical expiry and input contracts passed5tests. Review guard
  passed4tests; coarse judgments never create exact whole-song human references.
- Matched100step smoke fits both COMPLETE (~38/~37s,396MBpeak allocated GPU):
  blank-dominated, no useful accuracy claim. Scratch1000step overfit diagnostic
  COMPLETE321.9s: training weakCER55.7%, dev87.9%; best checkpoint selected by weak
  dev loss, not final training loss. This is NOT a pretrained-vs-scratch result
  or scaling result. Preserved`results/{smoke-*,overfit-scratch-v2}`; no serving.
- Received replay now exercised with the new selected scratch checkpoint:
  187packets/44.88s of exposed development audio, plain lyrics only, no reference
  times supplied. Startup1.99s, serviceP95 .137s, max startup queue1.76s. This is
  a functional partial replay, not highlighting accuracy or live-browser proof.
  Tracker thresholds/recovery remain experimental; no verified feature quality.
- Offline unprompted Whisper triage of same3clips COMPLETE (online-ctc venv).
  Model disagreement is not human truth. Original wrong-venv failed attempt
  retained. No new model download needed. All large outputs/audio stay ignored.
- Audit UI initially hid lyrics below fold and Python static server could not
  seek audio. Fixed with short3clip page and byte-range loopback server. Browser
  confirmed requested58s->actual59s after1s playback;4HTTP range tests passed.
- Combined focused suite: **16 tests PASSED** after the final source edits;
  compileall and diff checks passed. Compact receipt:
  `docs/evidence/2026-10-16/custom-pilot-start-v1.json`.
- New supplied-chart converter uses the official UltraStar **15/BPM seconds per
  tick** plus GAP milliseconds. Preserves note/singing ends and melismas; rejects
  unsupported timing modes. Four independent clock/gap/mode/melisma tests pass.
  New review puts lyric/play/verdict above the fold, offers early/middle/late/
  intro checks and optional offset diagnosis. Browser QA passed real seeking,
  highlight start/end, export source hashes, persistence and no page errors for
  all9lyric excerpts. This verifies UI behavior, **not lyric/timing accuracy**.
  `qa-fixture-export.json` is synthetic browser QA, never a listening judgment.
  Failed download attempt`human-review-v1` preserved; corrected selector uses
  explicit non-DRM audio-only formats and installed Node runtime. No ASR labels
  or automatic acoustic offset correction were used for the new three charts.
  Compact source/hash/verification receipt:
  `docs/evidence/2026-10-16/human-chart-review-v1.json`.
- New `HumanCorpus` pins the chart/source manifest and actual owner report,
  validates converted/audio hashes, derives phrase/note/gap supervision without
  teachers and rejects synthetic reviews or inferred word-level certification.
  125available train crops/2artists,51dev/1artist; diagnostic uses8fixed examples
  each. All3recordings are exposed regression data. Gap labels remain supplied-
  chart negatives, not verified absence of omitted vocals. Crop/report guards
  pass2tests; stream/gradient/reset/no-pretrained-load contracts pass4tests.
- **Human-chart scratch diagnostic COMPLETE**,1200steps/242.92s fitting time.
  Initial240s cap checkpointed1191; own optimizer/RNG resumed to1200 under300s cap.
  Final training CER29.23%, dev98.03% on the tiny diagnostic; selected step200 by
  predeclared dev loss, with100%devCER. This is overfit/plumbing evidence, not a
  useful model, main pilot, initialization comparison or scaling result.
  Weights/source/history/replay remain ignored at`results/human-scratch-{diagnostic,replay}-v1`.
  Compact receipt:`docs/evidence/2026-10-16/human-scratch-diagnostic-v1.json`.
- **Incremental scratch candidate implemented**,5,530,910parameters. Per-frame
  LayerNorm/fixed PCM scaling, cached valid-convolution tails and GRU state,
  dropout0; accepts1–3840sample packets. Changes normalization/history, so needs
  new training; never load old weights and claim equivalent optimization.
  Original`model.py` hash and existing weights/results unchanged. Trainer primes
  each crop with up to8s preceding audio, no gradients; inference carries GRU
  state until reset. Long-history generalization remains unverified.
- Runtime probe COMPLETE:`results/laptop-runtime-v1`,30.72s exposed recording,
  FP32/4CPUthreads/240ms cadence and release delay. Acoustic P95 windowed:
  CPU524ms/GPU58ms; incremental:CPU35ms/GPU11ms. CPU windowed max warm queue20.58s;
  others0. Excludes tracker/capture/transport; startup separate. Batch4 training
  with7.20s crops+8s priming:0.221s/step,1.20GiB allocated/1.71GiB reserved GPU.
  Short runtime/capacity probe, no quality/epoch-time/endurance claim. Laptop
  sufficient for current pilot; **no cloud needed yet**.
- **28 focused tests passed**, including arbitrary-chunk forward/gradient parity,
  future exclusion, train/eval function, clocks/bounded buffers, primed loss grid
  and joint acoustic/tracker seek reset; original windowed contracts still pass.
  One-step real incremental fit and30s/8.88s received replays COMPLETE. These
  validate optimizer/checkpoint/replay contracts, not highlighting accuracy.
  Replay v2 corrects history metadata for persistent GRU; v1 preserved.
  Compact receipt:`docs/evidence/2026-10-16/incremental-runtime-v1.json`.
- `MusdbCorpus` supports complete manual sections up to12s, ambiguity exclusion,
  overlapping-gap rejection, source/review hashes and no invented framewise
  activity from whole vocal sections. Optional original-vocal RMS proxy labels
  loud vocal interiors and quiet author-marked gaps; it is weak energy evidence,
  not human sung boundaries or inference input. `--no-voice-proxy` isolates it.
  `--song-limit` supplies deterministic nested subsets for data-scaling fits.
- Incremental pretrained control transfers only cached speech CNN kernels; same
  LayerNorm/GRU/heads/priming/loss. Tests verify only kernels change. Full pretrained
  context encoder remains a separate, larger architecture baseline. Scratch and
  CNN-pretrained one-step MUSDB fits COMPLETE, same0.50GBpeak GPU. Contract tests,
  not useful models; pretrained run's frozen prose mistakenly says"scratch"
  while its actual contract sayspretrained. Trainer prose corrected prospectively.
- Final combined suite **34 tests PASSED** in12.064s; compileall/diff checks pass.
  New listening UI validated playback/seeking, original-vocal switch, source-hashed
  export, unreviewed defaults and persistence. Synthetic QA export is not human
  evidence. Owner notes extra words after third check: playback originally added
  1scontext; next section exists. UI now makes context optional, stops at section
  end by default and marks before/inside/after. Existing judgments remain keyed
  to unchanged source manifest. No label error inferred from that comment.

## Owned jobs and next action

- First substantial scratch fit **externally stopped after checkpoint1000**.
  exec63653/PID4288 terminal/exit1, verified no remaining process. Dev CER100%
  at500/1000; loss decrease did not yield decoding. CPU diagnosis at500 found
  probability difference~1.5e-8real-vs-zeroed crop audio, all16text examples empty.
  Sample layer-flow:51.65%GRUunits saturated >|.99|; CNN CTC-gradient norm.000652
  vs7.79output head. Training/development both fail: not a generalization-only
  diagnosis. All files preserved;`results/musdb-scratch-pilot-v1/external-stop.json`
  is terminal authority, original`run.json`still saysrunning. Receipts:
  `scratch-collapse-v1.json`,`ctc-learning-diagnosis-v1.json`.
- v2scratch **stopped at checkpoint500**,exec72988/PID34256 terminal/exit1.
  `results/musdb-scratch-pilot-v2`. Same source/data/architecture/optimizer/seed;
  changes only blank-bias initialization to training-density prior.920283. Not
  pretraining, fixed probabilities or a proven fix.10,000updates/microbatch4/eval250,
  cumulative
  cap3600s; source/data/optimizer/RNG snapshots/checkpoints. Command:
  `train.py --source musdb --architecture incremental --cohort
  experiments/streaming-pilot/results/musdb-corpus-v1 --review
  docs/evidence/2026-10-16/musdb-owner-spotcheck-v1.json --output
  experiments/streaming-pilot/results/musdb-scratch-pilot-v2 --mode pilot
  --initialization scratch --blank-initialization empirical --steps10000 --eval-every250 --microbatch4
  --max-seconds3600 --deadline1792288800` (separate option/value tokens).
  [Concrete local run plan](../experiments/streaming-pilot/LOCAL_RUN_PLAN.md).
  No useful quality result: devCER100% at250/500. CPU diagnosis at250 found
  real-vs-silent probability difference~5e-7 and empty text on all8sampled text
  sections. This targeted bias repair did not fix audio dependence. All outputs
  preserved, external-stop.json authoritative; `scratch-collapse-v2.json` receipt.
  CPU/network acquisition exec59903 and
  full preparation exec66681 COMPLETE/exit0.25.5GBfree after preparation.
- Matched CNN-pretrained control COMPLETE/exit0,exec36644/PID36064,
  `results/musdb-cnn-pretrained-control-v1`. Same v2data/model/loss/optimizer/seed/
  blank-prior,500updates/eval250/microbatch4/cap600s. Only speech CNN kernels
  transfer; no full encoder claim. Dev CER100% at250/500. Exactsource/train/dev/
  optimizer/seed match scratchv2; actual500updates/2000draws each. CPU diagnosis
  atselected250shows weak audio dependence(~2.6e-4vs5e-7scratch), stillall8text
  decodes empty. No convergence-limit or full pretrained-encoder conclusion.
  Receipt:`cnn-initialization-control-v1.json`. CPU diagnosisexec33460 COMPLETE.
- New spectral scratch candidate:`mel_model.py`, fixed25msHann/rFFT/80mel+energy,
  four residual causal temporal convolutions/three256uniGRUs, same20msframe grid.
  No pretrained features/weights.4independent spectral/chunk-gradient/future/
  priming/reset/bounded-state tests PASSED. Trainer/replay/diagnosis support it;
  new benchmark option`--architecture mel`.2,068,766parameters; architecture AND
  capacity differ from raw5.53M, so not an initialization-only ablation. CPU
  capacity probeexec6448 COMPLETE:4exposed MusicDelta training sections,200updates,
  CER100%→46.43%. Not generalization/scaling/highlighting evidence.
  Serial laptop runtime COMPLETE:`results/laptop-runtime-mel-v1`,30.72s/FP32/
  4threads/240mscadence/context. AcousticP95CPU5.94ms/GPU3.41ms,0warm backlog,
  9128float32cached elements. Batch4crop7.20s+8spriming:0.0736s/step,
  125,048,832Ballocated GPU. Different size/features; no quality-equivalent
  speedup claim. Excludes tracker/capture/transport and thermal endurance.
  Receipt:`mel-scratch-runtime-v1.json`.
- **Owned heavy GPU job running:**exec45864/PID30820,
  `results/musdb-mel-scratch-pilot-v1`,`train.py --source musdb --architecture mel
  --cohort experiments/streaming-pilot/results/musdb-corpus-v1 --review
  docs/evidence/2026-10-16/musdb-owner-spotcheck-v1.json --output
  experiments/streaming-pilot/results/musdb-mel-scratch-pilot-v1 --mode pilot
  --initialization scratch --blank-initialization empirical --steps10000
  --eval-every250 --microbatch4 --max-seconds3600 --deadline1792288800`
  (separate option/value tokens). No model warmstart from the capacity probe.
  At250–1500dev CER100%.250CPU diagnosisexec39272 COMPLETE:real-vs-silent
  probability delta~.0013and temporal logitstd~.038; devcorrect-textCTC5.20vs5.92
  on silence, reversed-audio5.20. Acoustic dependence improved, lexical order
  not yet useful. Continue to2000with diagnosis; do not equate loss or voice
  improvements with working highlighting. New stop-request.json marker supports
  cooperative checkpointed stops for this run. One heavy GPU job only.
  Scratch exec2911/resume and replay exec1196 exited0. Two loopback audit servers remain:
  exec29359/PID10508 (venv wrapper21556),`serve_audit.py --directory
  experiments/streaming-pilot/results/audit-v1 --port8794`.
  User exported review; do not request it again.
- New human-chart UI:`http://127.0.0.1:8795/quick.html`, exec30536/PID37768
  (wrapper24024), same server with`--directory
  experiments/streaming-pilot/results/human-review-v2 --port8795`.
  Export`spotifixer-human-karaoke-review.json`; unreviewed checks stay unreviewed.
  Keep the three inspected recordings as regression data, never untouched test.
- MUSDB UI:`http://127.0.0.1:8796/`,exec6349,`serve_audit.py --directory
  experiments/streaming-pilot/results/musdb-audit-v2 --port8796`.12short checks;
  owner reports all checks good; export not required again. Source section
  boundaries are coarse, not highlighted sung-line gold. The source listening
  audit is resolved at sample level; the full-corpus fit has started. DALI owner
  access request pending; no DALI files available.
- Next: diagnose the matched control and spectral scratch candidate before
  extending; do not run more blank-initialization variations or scale collapsed
  models. Coarse section labels still do not supply sung-line boundary gold.
  Current combined focused suite: **42tests PASSED** in30.032s, covering preserved
  raw baseline plus spectral model/stream/gradients, reviews and replay. CPU CLI
  spectral-checkpoint replay processed3.1415s/14packets including344sampletail;
  source is an exposed training recording, plumbing-only. Regression inputs and
  original/failed attempts remain preserved. No live-browser quality claim.
  The short matched CNN-initialization control is complete; a useful converged
  comparison remains outstanding. After useful convergence, run nested
  25/50/74song scaling; retain actual exposure/compute. DALI can expand toward
  roughly200songs after access and audit. Do not treat the three metal-chart
  examples or12new source checks as whole-corpus certification.
  [Architecture rationale](../experiments/streaming-pilot/DESIGN.md): exact5.5M/
  three-GRU choice is a baseline, not an optimum. After the data pilot is ready,
  compare a small scratch streaming Conformer under common inputs/loss/tracker/
  context and comparable compute; distinguish architecture from initialization.
  [Source/data-scale notes](research/HUMAN_TIMED_SOURCES.md) distinguish planning
  estimates from evidence:1000songs (~50–67h whole music at3–4min/song) is a
  credible pretrained-adaptation target, not a verified sufficient sample size.
  Pretrained control initializes only the CNN, unlike the paper's full pretrained
  context encoder. Extend nested data scales after access; preserve artist-held
  development/test boundaries and measure actual first-listen quality/latency.
  Current owner choice: scratch CNN/GRU/CTC first, pretrained comparisons retained.
  Exact cached pretrained control is wav2vec2-base-960h, already failed in the
  previous causal pipeline; it has no verified advantage on the new task. DALI is a
  preferred larger training candidate after access/filtering/audit, independently
  corrected held-out references for evaluation. Neither initialization must win.
  Reuse model/trainer/evaluator after repairing data, then matched initialization/
  scaling trials and actual availability scoring against strongest NUS forward.
- Strongest old regression baseline remains original NUS weighted forward v10:
  five coverages53.10/69.08/80.93/68.06/73.10%; none passes old gates. Compare at
  all-displayed-time precision with actual compute/queue, not old sung-only score.
  Frozen predictions rescored with the unchanged existing evaluator in
  `weighted-forward-all-display-v1.json`: display precision55.51/65.99/68.04/
  59.26/58.91%, with35.4–56.4seconds of highlighting during reference gaps.
  These are previously exposed regression references and historical event costs,
  not fresh runtime or independent new-test evidence. No old outputs modified.
- Replay now snapshots model weights before loading/hashing; CPU mode does not
  occupy the GPU lock; incremental handles final partial packets and defaults to
  zero release delay (still25ms receptive field). Original windowed behavior and
  prior outputs preserved. Three focused tests pass, including future-packet
  replacement through native resampling and actual CPU replay/event validation.
  Real CLI smoke processed1.01s/5packets including50ms final tail. v1CLI smoke
  used unrelated lyrics and is plumbing-only; v2uses matching manual text. Neither
  is a quality result. Prepared5exposed regression recordings+plain lyrics at
  `results/regression-input-v1`, no reference payload read; independent240ms
  block resampling matches old NUS timing plus declared PCM16 rounding difference.
- CPU-only jobs in progress, without another GPU job: learning diagnosis
  exec94694 (`results/mel-learning-diagnosis-v2`) and first complete jam01 replay
  exec63994 (`results/mel-jam01-replay-v1`). Both snapshot the live checkpoint
  before use. Replay receives only PCM/plain lyrics; references enter only after
  predictions are frozen. Empty greedy transcripts need not by themselves prove
  the lyric-conditioned tracker is useless; measure it directly without relaxing
  its thresholds or promoting an underfit model to the extension.

Keep every historical receipt/state intact. No feature promotion or success claim.
