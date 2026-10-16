# Spotifixer current work period

Updated 2026-10-16T21:54Z. **Feature incomplete; scratch training is now primary.**
Starting commit`2d7b623`; previous chat remains paused. This chat's Goal was
created separately and reports PAUSED after interruption. Owner said continue;
no exposed tool can resume a Goal, so do not claim ACTIVE without verification.

- Deadline unchanged: **October17,2026,22:00 America/Toronto =
  2026-10-18T02:00:00Z (1792288800)**. Checkpoint unfinished work then.
- Current owner direction is in AGENTS.md. One agent/one heavy GPU job. Old
  storage caps removed; local first. Paid cloud needs approved plan/max charge/
  total ceiling. No paid run, external upload, push or rollout authorized/used.
- Latest steering prioritizes human-authored/corrected timed lyrics. YouTube
  acquisition permitted; open-source-only data is not required for private work.
  Preserve source terms and recording identity. Do not resume SOFA variations.
- Owner now explicitly prefers scratch training after previous YOLO fine-tuning.
  All learned acoustic weights start randomly. Pretrained models are secondary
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
  (free noncommercial research/CC BY-NC-SA); no request sent or DALI data acquired.
  Published counts are not current retrievable audio counts. Its105v1ground-truth
  songs verify global parameters, not every word. MUSDB18
  has45English songs with explicitly manually corrected word timestamps. HSD is
  Chinese/Japanese, not English. YouTube auto captions/auto sync are excluded.
- LRCLIB12-song availability probe stopped on the **first HTTP503**. This is an
  access gap, not zero lyric coverage. No retry storm. Production extension
  already fetches matched LRCLIB timestamps; no shipped files changed.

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

## Owned jobs and next action

- No training, teacher or replay running; GPU process list empty after completion.
  Scratch exec2911/resume and replay exec1196 exited0. Two loopback audit servers remain:
  exec29359/PID10508 (venv wrapper21556),`serve_audit.py --directory
  experiments/streaming-pilot/results/audit-v1 --port8794`.
  User exported review; do not request it again.
- New human-chart UI:`http://127.0.0.1:8795/quick.html`, exec30536/PID37768
  (wrapper24024), same server with`--directory
  experiments/streaming-pilot/results/human-review-v2 --port8795`.
  Export`spotifixer-human-karaoke-review.json`; unreviewed checks stay unreviewed.
  Keep the three inspected recordings as regression data, never untouched test.
- Next: broaden genres/source pairing before rebuilding roughly200
  training songs. Three mostly metal songs do not establish corpus reliability.
  [Architecture rationale](../experiments/streaming-pilot/DESIGN.md): exact5.5M/
  three-GRU choice is a baseline, not an optimum. After the data pilot is ready,
  compare a small scratch streaming Conformer under common inputs/loss/tracker/
  context and comparable compute; distinguish architecture from initialization.
  [Source/data-scale notes](research/HUMAN_TIMED_SOURCES.md) distinguish planning
  estimates from evidence:1000songs (~50–67h whole music at3–4min/song) is a
  credible pretrained-adaptation target, not a verified sufficient sample size.
  Current prototype initializes only the CNN, unlike the paper's full pretrained
  context encoder. Compare nested50/100/200 before500/1000; preserve artist-held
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

Keep every historical receipt/state intact. No feature promotion or success claim.
