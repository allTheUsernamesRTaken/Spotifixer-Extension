# Spotifixer current work period

Updated 2026-10-16T21:00Z. **Feature incomplete; data-source redesign in progress.**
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
  URLs across29infofiles (some staging/non-English);160,870bytes. No audio yet.
  DALI is human-karaoke origin with automatic audio/global timing adjustment;
  its105v1ground-truth songs verify global parameters, not every word. MUSDB18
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
- Received replay harness implemented/compiles, not exercised end to end yet.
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

## Owned jobs and next action

- No training, teacher or replay job running. One loopback audit server remains:
  exec29359/PID10508 (venv wrapper21556),`serve_audit.py --directory
  experiments/streaming-pilot/results/audit-v1 --port8794`.
  User exported review; do not request it again.
- Next: acquire a few finished English human karaoke charts with explicit source
  recordings; implement note/time conversion, check edition/global offset/starts/
  singing ends/gaps; rebuild artist-held-out pilot on stronger supervision.
  Reuse model/trainer/evaluator after repairing data, then matched initialization/
  scaling trials and actual availability scoring against strongest NUS forward.
- Strongest old regression baseline remains original NUS weighted forward v10:
  five coverages53.10/69.08/80.93/68.06/73.10%; none passes old gates. Compare at
  all-displayed-time precision with actual compute/queue, not old sung-only score.

Keep every historical receipt/state intact. No feature promotion or success claim.
