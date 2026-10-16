# Spotifixer current checkpoint

Updated October16,2026 ~07:47UTC. **Feature incomplete:** completed-recording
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

**exec86702 RUNNING**, one CPU shared-acoustic weak-validation replay, no helper:

```powershell
.\experiments\lyrics-alignment\.venv\Scripts\python.exe -X utf8 experiments/online-nus/replay_phone_duration.py --output experiments/online-nus/results/phone-duration-validation-v1 --deadline 1792288800
```

Teacher80038/trainer99342/cadence20971/control73143/dense69610 COMPLETE;
all15predictions frozen together before refs. Both dense heads and matched
pretrained control REJECTED overall; linear fresh03 alone passed.
New frozen plan1cb31ef `duration-phone-plan-v1.json`, normalized phone HMM and
mean-posterior prior correction. Fit COMPLETE4.77s, train64only, no new NN weights;
`results/phone-duration-v1/parameters.json`, SHA256
`2b9a452303a0fed8408e72bc631983263c64efd9382e9282a7f6ed36d0356ce9`.
Independent exhaustive HMM path check error1.39e-16 and future-prefix test passed;
actual received12s smoke1304 passed6candidates, no quality/reference scoring.
Current replay compares linear/temporal x rawCTC/rawHMM/prior-correctedHMM on
exact10heldout weak-validation artists, source frozen per attempt.
After exec86702 completes, run `select_phone_duration.py` (default paths):
verifies all60predictions first, scores MODEL-generated CTM intervals only,
selects lowest equal-artist mean sung-line NLL with1e-12floor; no human fitting.
Then `replay_phone_duration.py --selection experiments/online-nus/results/phone-duration-validation-v1/selection.json --output experiments/online-nus/results/phone-duration-causal-v1 --deadline 1792288800`.
Freeze all5selected regression predictions before human reference scoring;
write/use a dedicated evaluator for this output layout, same original quality gates.
Record results and choose the next action; don't promote silver loss alone.
All commands use existing venvPython. No simultaneous model/helper job.

Windows model lock `experiments/cached-alignment/results/legacy.lock`; inherited
Linux lock `legacy-linux.lock` prevents overlapping orphan model children.

Python3.11 environment: `experiments/lyrics-alignment/.venv/Scripts/python.exe`.
Its Windows launcher spawns base Python; inspect the actual serving PID when
measuring memory/stopping processes. No browser reload/action is needed now.

## Current ML iteration

Frozen pland472179 `experiments/online-nus/muljam-dense-phone-plan-v1.json`:
matched linear(10,280parameters) and causal temporal(90,408) frameCE heads
over the untouched pretrained NUS256dim bottleneck,40classes. Original fullsong
NUS model generates phone supervision; SPNignored, SILbackground, no human labels.
Same64training/10weak-validation artists. One song/artist, no replacement.
All74teacher songs COMPLETE,592,903frames/59ignoredSPNframes,745,782,864bytes;
3449.66s summed batch walltime. Exact inputs/labels/run hashes independently
rechecked, `evidence/2026-10-16/muljam-dense-teacher-v1.json`.
Dense heads COMPLETE:10.75s/17.33s GPU, selected steps3000/1000 by weakCE;
CE1.307/1.119, silver speech agreement36.17/35.87%, not timing accuracy.
`evidence/2026-10-16/muljam-dense-training-v1.json`. No human references read.
Cadence amendmentdd60cb7 PASSED on actual saved16kmono tabcapture:24vs60chunk
maxfeatureerror3.34e-6, maxphoneerror5.72e-6, exact received-prefix invariance;
actual feature ageP95.75s->.27s, workerP95~11-13ms at24frames. No delay/shift.
`evidence/2026-10-16/acoustic-cadence-v1.json`.
All15causal predictions frozen before human scoring: linear coverage
49.08/62.28/86.88/70.91/73.06%, precision68.46/71.80/96.78/83.86/80.88%;
temporal46.64/35.60/68.51/73.10/52.38%. REJECTED overall; linear fresh03 passes.
Matched24frame pretrained control48.02/56.11/78.65/75.33/64.70%coverage,
also REJECTED. P95compute+queue~14-36ms; readinessP95.27s separately.
Receipts `evidence/2026-10-16/dense-cadence-frozen-v1.json`,
`muljam-dense-phone-v1.json`, `xent-phone-v2.json`. Neural weights remain research-only.
All CTM word sequences and feature/teacher frame grids passed. Labels exporter
independently matched55,531prior MODEL-generated frames exactly,40classes;
`evidence/2026-10-16/dense-label-contract-v1.json` (no human annotations).

Original features COMPLETE (exec57322):74songs,511,880training frames,
1008.14s summed batch walltime, cohort1,858,123,240bytes (<2GiB). Fullprecision
feature arks are reused; original CTClines had1504/318crops/7469.04strain seconds.

Previous lineCTC trial9370a57 COMPLETED (exec54604/23187), all10frozen before refs,
REJECTED:linearcoverage1.77/1.06/12.38/28.74/5.22%, temporal0/1.36/1.75/2.08/.99%.
Training38.99/47.08s GPU, selectedsteps3000/400 by weakCE, not timing accuracy;
P95service32-38ms. `evidence/2026-10-16/muljam-training-v1.json` and`muljam-ctc-v1.json`.
Direct pretrained xent-phone ablationedc23a6 also COMPLETED (exec71027), all5frozen:
coverage45.31/45.87/71.79/65.00/56.12%, precision61.12/62.54/88.96/72.18/64.54%.
REJECTED. Exact21,239,240parameters,5448PDF->40groups, NumPyerror4.76e-7 and
220frame exactfutureinvariance confirmed; `evidence/2026-10-16/xent-phone-v1.json`.
All failed weights/receipts preserved; neither trial is served.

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

Each head seed0, AdamWlr.001, batch16,3000steps/30min maximum,
uniform training artist/128framewindows with pastcontext; lowest mean dense
silver-validation frameCE selected checkpoint including initial. Teacher finished
before fitting; source/curves remain frozen. CPU/GPU and causal head parity passed.
All10predictions on jam01/jam02/fresh03/fresh08/new01 completed/hashed/frozen
before evaluator read references. Same per-song gates: coverage>=85%,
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
26,748,882,944bytes. Verify fresh allowance before any scheduling; lastcheck67%used,
primary reset1792146865 (October16 06:34:25Toronto), no continuation scheduled.
Latest81%used/49%weekly; refresh before scheduling. Replay provenance now reads
the actual training plan and includes the cadence amendment in24frame snapshots.
`.gitattributes` now preserves Bash LF; Git CRLF previously broke WSL startup.

All earlier causal candidates failed and remain research-only: Whisper/CTC
baselines, six-artist CTC adaptation, weighted forwardv10, transition MAP/full
and speech-only, pretrained xent, received-window Demucs and six-artist phone
head. Details/receipts are preserved. A prior human-reference-fitted risk gate
violated annotation authority and was removed; never reuse it for serving.

Full earlier checkpoint/history, including frozen receipt paths and failed
commands: [preserved status archive](PROJECT_STATUS_20261016_0600.md).
Start with this compact checkpoint; consult that archive only for needed details.
