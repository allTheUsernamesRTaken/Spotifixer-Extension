# Spotifixer current checkpoint

Updated October16,2026 ~06:33UTC. **Feature incomplete:** completed-recording
cached syncing works; reliable first-listen syncing is not established.

## Authority and continuation

- Owner's clarified deadline: **Saturday October17,22:00 America/Toronto =
  2026-10-18T02:00:00Z, epoch1792288800**. Preserve across resumes. It supersedes
  the expired original deadline in the native Goal objective. A budget stop is
  an unfinished checkpoint, never completion.
- Native Goal ACTIVE when last checked after owner resumed05:35UTC. Same chat
  `01a13ef0-201b-78d3-a7b4-0141b193e239`; one agent, GPT-6.1 Sol/High/Standard
  requested, one heavy job at a time. No paid service/cloud, credits, uploads,
  pushes or rollout used. Owner asked about cloud; current device is sufficient.
- Choose/execute next experiments autonomously, including after negative results.
  Human timing references are **evaluation only**, never fitting/selection data.
  All20previously inspected English songs are development/regression data.
- No continuation currently scheduled. Existing automation
  `spotifixer-reset-checkpoint` is paused. Verify fresh displayed allowance/reset
  before arranging any one same-chat continuation; don't reuse old reset times.

## Owned job now

**exec80038 RUNNING**, one CPU offline teacher batch job, no helper or GPU job:

```powershell
.\experiments\lyrics-alignment\.venv\Scripts\python.exe -X utf8 experiments/online-nus/prepare_dense_phone_teacher.py --deadline 1792288800
```

Output`experiments/online-nus/results/muljam-dense-teacher-v1/manifest.json`;
first8song batch running, cap1.25GiB, preserve partials/check live handle before
restart. Compiled label exporter db100a2 uses model transitions only, SPNignored.
Dense trainer implemented, Python syntax passed, **not yet run**. After teacher
complete, run`train_dense_phone.py --deadline 1792288800`, then existing
`replay_muljam_ctc.py --training experiments/online-nus/results/muljam-dense-phone-v1 --output experiments/online-nus/results/muljam-dense-causal-v1 --deadline 1792288800`,
then`evaluate_muljam_ctc.py --input experiments/online-nus/results/muljam-dense-causal-v1 --receipt docs/evidence/2026-10-16/muljam-dense-phone-v1.json --plan-commit d472179`.
All commands use the existing venvPython; run sequentially and freeze all10before
refs. Trainer's3000step/weakframeCEselection recipe frozen ind472179; same heads,
artists, original frozenfeatures and direct decoder. Do not reuse failed lineCTC
weights or alter confidence/quality gates.

Prior exec23187 COMPLETED terminal0; all10predictions
were frozen/hashed before independent evaluation. Both CTC heads REJECTED:
linearcoverage1.77/1.06/12.38/28.74/5.22%, temporal0/1.36/1.75/2.08/.99%.
P95service32-38ms; wrong predictions, not compute backlog. No serving changes.
Receipt`evidence/2026-10-16/muljam-ctc-v1.json`; trained weights retained.
Next frozen plan`experiments/online-nus/xent-phone-plan-v1.json`: existing pretrained
xent state posteriors collapsed exactly to40basephones, direct frozen phone
filter instead of the previously failed HMMgraph. No fit/download/gatechange.
That direct xent-phone ablation also COMPLETED (exec71027terminal0), all5frozen
before refs:coverage45.31/45.87/71.79/65.00/56.12%, precision61.12/62.54/88.96/
72.18/64.54%. REJECTED. Exact pretrained21,239,240parameters preserved, all5448PDFs
unambiguously mapped;100actualframe NumPyaggregation error4.76e-7, prefix220frames
exactfutureinvariance. Receipt`evidence/2026-10-16/xent-phone-v1.json`.
Next frozen plan`muljam-dense-phone-plan-v1.json`: same64/10artistcohort, existing
fullsongNUS teacher generates dense phone labels (SPNignored); matched frameCE
heads, same frozen causal decoder/gates. No new data or human-reference fitting.

Last completed replay command (do not repeat completed runs):

```powershell
.\experiments\lyrics-alignment\.venv\Scripts\python.exe -X utf8 experiments/online-nus/replay_muljam_ctc.py --deadline 1792288800
```

Output `experiments/online-nus/results/muljam-causal-v1/`.
Do NOT score references until all10predictions frozen.json exists/validates.
Poll the **same handle** before considering restart; an observation timeout
is not process termination. Trainer's latest/best own checkpoints preserved.
Prior exec57322 COMPLETED terminal0:74/74features,64train/10valid,511,880training
frames,1008.14s summed batch wall time. Cohort1,858,123,240bytes (<2GiB),
maxfloat16crop quantizationerror.0075302; fullprecision original feature arks kept.
All past/failed attempt folders preserved.
Prior exec54604 COMPLETED terminal0:both3000step fits. Linear38.99s GPU, selected
step3000, weakvalidationCTC25.140->3.919/PER.8415, peakallocated39,203,328bytes.
Temporal47.08s, selectedstep400byfixedweakCE25.546->3.366/PER.8447, peakallocated
86,532,096bytes. Later temporal checkpoints overfit. These are WEAK LABEL metrics,
not causal lyric timing accuracy or totalVRAM. Model/head source and full curves
saved under`experiments/online-nus/results/muljam-ctc-v1/`.
Windows model lock `experiments/cached-alignment/results/legacy.lock`; inherited
Linux lock `legacy-linux.lock` prevents overlapping orphan model children.

Python3.11 environment: `experiments/lyrics-alignment/.venv/Scripts/python.exe`.
Its Windows launcher spawns base Python; inspect the actual serving PID when
measuring memory/stopping processes. No browser reload/action is needed now.

## Current ML iteration

Frozen plan9370a57 `experiments/online-nus/muljam-ctc-plan-v1.json`:
matched linear(10,280parameters) and causal temporal(90,408) phoneme CTC heads
over the untouched pretrained NUS256dim bottleneck. 39CMUbasephones+blank.
64training/10weak-validation artists,1504/318crops,7469.04s training audio.
One song/artist; fixed seed0 ordering, no outcome-based replacement.

Data acquisition COMPLETE:74exact tracks decoded/checksummed. Official mirrors
returned503; pinned public HF repack used exact bounded TAR ranges, no fullarchive
downloads. Headers34,310,656bytes, selectedOpus144,168,428bytes,
metadata47,014,554bytes. License/artist/test exclusions and provenance preserved.
No new pretrained weights. Receipt `evidence/2026-10-16/muljam-cohort-v1.json`.
Independent maintained audit passed all74audio/text checksums, distinct artistIDs
and Unicode-normalized names, no duplicate whole transcripts/audio payloads,
no excluded test/prior artist overlaps. Test CSV **file identities only** used
for exclusion; human text/times never used. Pretraining overlap remains unknown.

Preprocessing correction2422b50: default dither/compressed offline MFCC differed
from streaming features. Uncompressed MFCC alone did not solve it. Research-only
deterministic dither0 plus uncompressed40MFCC now matches on620actual16kmono
captured fixture frames: max3.159e-6, median1.788e-7, P956.557e-7. Original vendor
configuration and shipping runtime are unchanged. Failed ablations retained.
Amendment `experiments/online-nus/muljam-feature-amendment-v1.json`;
receipt `evidence/2026-10-16/muljam-preprocessing-v1.json`.

Received-only feature binary v2 compiled. With deterministic config, replacing
future PCM after7.2s leaves all220earlier emitted frames EXACTLY unchanged, while
later features change. P95worker roundtrip25.58/25.31ms on short CSD/development
fixtures. **Protocol evidence, not lyric accuracy.** Head packet/full and future
replacement checks passed; exhaustive small CTC graph check error1.11e-16.
Decoder frozen before training/quality outcomes: `muljam-decoder-plan-v1.json`,
open-ended CTC log-sums, linepathmass.9, nonblank evidence.5 within1.2s of received
endpoint; no hard commit/duration prior/playback delay. Mass isn't calibrated.

Training is complete; replay command is already running. After exec23187
completes, run evaluation (never start a competing trainer/replay):

```powershell
.\experiments\lyrics-alignment\.venv\Scripts\python.exe -X utf8 experiments/online-nus/train_muljam_ctc.py --deadline 1792288800
.\experiments\lyrics-alignment\.venv\Scripts\python.exe -X utf8 experiments/online-nus/replay_muljam_ctc.py --deadline 1792288800
.\experiments\lyrics-alignment\.venv\Scripts\python.exe -X utf8 experiments/online-nus/evaluate_muljam_ctc.py
```

Each head seed0, AdamWlr.001, batch16,3000steps/30min maximum,
lowest mean weak-validation CTC loss selects checkpoint including initial.
No human reference input. Check CPU/GPU and trained causal parity before replay.
All10predictions on jam01/jam02/fresh03/fresh08/new01 must complete/hash/freeze
before evaluator reads references. Same per-song gates: coverage>=85%,
precision>=95%, P95actualservice+queue<2s; missed lines retained. No serving
promotion merely for weak-loss improvement. Continue from evidence afterward.

## Working extension v1.2.9

- Provider LRCLIB timed/plain ->Lyrics.com->metadata-verified AZLyrics rawHTML.
  Native Spotify lyrics coexist with independent Spotifixer view.
- First listen to unsynced lyrics stays plain. Explicit tab capture ->key-auth
  loopback helper ->near-complete recording ->native NUS CPU alignment ->validated
  estimated cache for later listens. No future/DRM stream extraction.
- Extension retains50timestamp versions/2MiB, exact track/text and<=100ms duration
  matching, helper/key-off replay. New learning still needs local helper/capture.
- v128 bounded12s/384kB lyric-loading preroll; v129 one active/two queued durable
  alignments, integrity-checked restart recovery,3attempt maximum, distinct retry
  outputs, inherited Linux lock; pause/stalled-PCM capture guards and queued labels.
- Latest browser suite86passed/2opt-ins skipped; helper33passed/1compiled opt-in
  skipped. Actual-model capture/cache/helper-off QA45.4s; process-kill/restart
  recovery12.29s reproduced exactCTM with original inputs/PCM unchanged. Isolated
  stdlib actual runtime6.75s. `evidence/2026-10-16/v129-recovery.json`.
- Package `artifacts/spotifixer-1.2.9-20261016-051454.zip`,31,701bytes,12runtimefiles,
  no audio/model/key. Controlled Chromium actual reload/persistent restart works.
  Real authenticated Edge remainsv126; internal edge:// reload needs human, and
  has not been requested while owner sleeps. Real v126 Fireflies cached replay
  and native GoodTime coexistence passed; no claim of realSpotify v129 testing.
- Original Fireflies cache unchanged: SHA256
  `5161e37993d9fe3aca2c2c743d8f5c662312936587d1378a4db556b39b1d8db8`.
  Native helper start: `./scripts/start-local-sync.ps1 -Deadline 1792288800`;
  `-CacheOnly` serves cache using stdlib only.
  Correct cache-only RAM24.05MiB/.156s startup/15msmedian lookup; old4.18MiB was
  the venv launcher and is explicitly superseded by its correction receipt.

## Resources and previous evidence

Global caps remain **5GiBnew downloads/15GiBnew outputs**, cumulative. New downloads
~2.22GiB; no new audio/weights outside the fixed cohort. Current cohort output
cap2GiB; feature script checks after each8song batch. Preserve allfailed outputs,
recordings, models and receipts; keep large assets ignored. Check free space
before new heavy work; do not treat host free-space delta as project output use.
Creation-time inventory found11,389,286,594bytes of current new project files
(10.61GiB), INCLUDING downloads, before last feature batches. This is a conservative
current-files check, not a measurement of deleted temps/overwritten old files.
`experiments/online-nus/results/resource-inventory-20261016.json`; latestC:free
28,824,530,944bytes. Verify fresh allowance before any scheduling; lastcheck30%used.
`.gitattributes` now preserves Bash LF; Git CRLF previously broke WSL startup.

All earlier causal candidates failed and remain research-only: Whisper/CTC
baselines, six-artist CTC adaptation, weighted forwardv10, transition MAP/full
and speech-only, pretrained xent, received-window Demucs and six-artist phone
head. Details/receipts are preserved. A prior human-reference-fitted risk gate
violated annotation authority and was removed; never reuse it for serving.

Full earlier checkpoint/history, including frozen receipt paths and failed
commands: [preserved status archive](PROJECT_STATUS_20261016_0600.md).
Start with this compact checkpoint; consult that archive only for needed details.
