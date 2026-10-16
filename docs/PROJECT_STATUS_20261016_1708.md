# Spotifixer current checkpoint

Updated October16,2026 ~16:53UTC. **Feature incomplete:** completed-recording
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
- Owner switched accounts and explicitly resumed08:20UTC, reporting05:04reset.
  Native Goal ACTIVE. Old one-off `spotifixer-reset-checkpoint` PAUSED via native
  update; read-only scheduler verification confirmed next_run_atNULL. No current
  continuation scheduled. New account usage tool isn't exposed in current tools;
  don't reuse the old account's reset or claim the new time is tool-verified.

## Owned job now

**exec22879 RUNNING**, one GPU/no helper:
`experiments/lyrics-alignment/.venv/Scripts/python.exe -X utf8 experiments/online-nus/train_sofa_frame.py --output experiments/online-nus/results/sofa-adaptation-v1 --deadline 1792288800`.
Exact74song dataset/teacher hashes/classes passed;1,138,422,540bytes PCM in RAM.
Pre-fit contract PASSED: actual controlled-browser CSD capture windowPCM exact,
training/inference preprocessing head outputs exact, independent uncertain
unit-mass boundary labels passed, all101,504,298gradient parameters finite.
`results/sofa-adaptation-v1/contract.json`. Head phase running, loss3.37at100steps
to2.08at700 on fixed MODEL validation; no selected adapted weights yet, no lyric
accuracy claim. Full phase follows in SAME owned process. Do not launch another
model/helper while this handle is live. Trainer writes selected states once at
phase completion; interrupted partial output preserved, new attempt required.
After training completes, implement adapted-weight received replay/contracts,
freeze all20MODEL validation predictions, select by actual availabilityNLL,
then all5selected human regression predictions. Continue from measured evidence.

Additive display precision implemented after old45head-trial scores froze:
10evaluation tests PASSED, plus all45old reports checked every old field EXACT;
original events/evaluations unchanged. `display-precision-contract-v1.json`.
Future adapted scorer must require the new95%overall display gate as well as
all existing gates, and retain both denominators. Source/tests prepared in
`experiments/streaming-alignment/{evaluate.py,test_streaming.py,verify_display_precision.py}`.

**exec56728 COMPLETE**, all5selected regression predictions froze before scoring:
`experiments/lyrics-alignment/.venv/Scripts/python.exe -X utf8 experiments/online-nus/replay_sofa_heads.py --selection experiments/online-nus/results/sofa-head-validation-v1/selection.json --output experiments/online-nus/results/sofa-head-causal-v1 --deadline 1792288800`.
Validation18139 COMPLETE/all40frozen before MODEL scoring. Selected vocals_ctc
by NLL21.145 vs raw_ctc23.622/vocals_edge25.862/raw_edge26.588. Mean silver coverage
3.73/3.25/5.44/2.47% respectively. MODEL-only zero-compute counterfactual changes
selected coverage only3.73->3.85%; acoustic quality, not just compute, fails.
`results/sofa-head-validation-v1/{selection.json,queue-oracle.json}`.
Actual max queue224.89s in vocals, .14s in raw; queue spikes exceeded final queue.
Do not optimize separator speed merely to serve this inaccurate model.
After all5regression freeze, score`score_sofa.py --family heads --human-regression --input experiments/online-nus/results/sofa-head-causal-v1`.
Then launch conditional adaptation if failed; fitting command below performs its
source/received-window/full-gradient contract before any optimizer step.
Selected vocalsCTC regression FAILED all5: coverage0/1.15/8.24/4.22/2.33%,
sung-only precision0/2.43/19.84/14.48/11.28%. ServiceP95 .337/.385/.344/.366/.421s;
quality remains the problem. `evidence/2026-10-16/sofa-head-causal-v1.json`.
Launching conditional `train_sofa_frame.py --output experiments/online-nus/results/sofa-adaptation-v1 --deadline 1792288800` next, one GPU/no helper.
Prior exec11661/86298/17002/19467 all COMPLETE, exit0.
SOFA context validation selected context0 by MODEL NLL23.177 vs23.593 at240ms;
silver coverage3.29/3.09%. All5selected human regression gates FAILED, coverage
3.55/4.55/19.57/.48/2.04%, precision28.25/12.59/35.15/8.83/4.36%.
`evidence/2026-10-16/sofa-validation-v2.json`, `sofa-causal-v1.json`.
Research44.1k->16k resampler overshoot originally failed jam01; e1094ec applies
the exact worklet clip/PCM16 conversion to received research resampling only.
Independent Node VM actual-worklet16000sample check bit-identical; all fixed
16kPCM16validation inputs unchanged. Original failedpartial retained.
`sofa-pcm-contract-v2.json`, `results/sofa-causal-v2/pcm-audit.json`.

Offline30sraw-mixture framehead oracle on exact10MODEL-labeled validation artists
COMPLETE:81,017known frames, speech agreement6.59%,background7.53%,falsevoice92.47%.
Existing htdemucs OFFLINE vocal oracle raises speech agreement15.09%,background
21.19%,falsevoice78.81%; exact same-window CTC parity0,1.12GBpeak GPU.
This uses future audio and MODEL labels, NOT causal/true accuracy. No human fitting.
Receipts `sofa-acoustic-oracle-v1.json`, `sofa-vocal-oracle-v1.json`.
Next frozen plan `sofa-frame-plan-v1.json`: received-only6s native vocal windows,
1s packets/.24s acoustic context; raw/vocals x CTC/frame+boundary graph. Upstream
aligner uses frame/boundary heads, unlike initial CTC trial. Verify normalized
graph and actual-capture prefix contracts first, then all40MODEL validation
predictions/selection, then selected5human regression. No new download needed.
Source implementation COMPLETE: `sofa_heads.py`, `sofa_edge.py`,
`replay_sofa_heads.py`; shared`score_sofa.py --family heads`.
Contract52362 PASSED: exact original-head parity, exact pre6s prefix acoustic AND
tracking state under future replacement for raw/vocals, later sensitivity,
stochastic graph/exhaustive47paths error1.11e-16, finite silence, bounded PCM.
Original67254 failed only verifier normalization on a constant separated window;
preservedv1, correctionv2 explicitly tests blank fallback and defers parity to a
nonconstant window. `sofa-head-contract-v2.json`.
Raw warm acoustic serviceP95~30ms; vocals~.91-.93s/1spacket, peak982MB. Thus
separation may cause backlog after tracking; actual queues will be measured.
Next run `replay_sofa_heads.py --output experiments/online-nus/results/sofa-head-validation-v1 --deadline 1792288800`.
After all40freeze,`score_sofa.py --family heads --input experiments/online-nus/results/sofa-head-validation-v1`;
then selected5replay/evaluation in`results/sofa-head-causal-v1`.
No browser reload or user action needed.

Prepared conditional next iteration, frozen plan a24451b
`sofa-adaptation-plan-v1.json`: existing64train/10weak-validation MODEL labels,
matched head-only/full101M adaptation, raw received6s windows, .24s packets/context,
last ready packet supervision, frameCE+.1boundaryBCE. Seed0,batch4 via independent
microbatches,2000steps/45min each, no AMP/TF32; weak loss selects initial or best,
never human timings. `sofa_data.py`/`train_sofa_frame.py` compile; independent
label/edge-grid CPU contract passed. GPU/data/full-gradient contract is built into
trainer BEFORE fitting and remains unrun while18139 owns the GPU. No trained
adapted state exists yet. Execute only if the current selected regression fails.
Pre-fit amendment`sofa-edge-label-amendment-v1.json`: pinned upstreambinarize
encodes each boundary with total de-smoothed mass1 across adjacent nativeframes.
Original prepared full-height30ms target would have inflated mass~10.34x.
Corrected to the exact expected upstream triangular encoder under uniform+/-15ms
MODEL uncertainty. Independent20k-point quadrature error7.35e-9, single-boundary
mass error6.76e-7. No optimizer step used original targets. Phone/data/crops/
optimizer/gates unchanged; original plan/source preserved. Trainer snapshots
both plan and amendment before fitting. This correction uses source math only.
Display-metric prospective strengthening frozen231323d/615a381 before fitting:
preserve old sung-only precision and add correct seconds/all physically displayed
seconds, including lyric gaps, with union handling for overlapping references.
Future promotion must ALSO pass95%overall display precision; old criteria remain.
Implement/test this additive evaluator metric after old head-trial scores freeze
(now complete). No historical receipts or prediction events will be overwritten.
Command: `train_sofa_frame.py --output experiments/online-nus/results/sofa-adaptation-v1 --deadline 1792288800`.
Standalone protocol-only check uses`--contract-only` with a DIFFERENT fresh output.
Best state held in CPU RAM, written once; final outputs<=512MiB. Interrupted
candidate is preserved; new attempt/source output required, no optimizer archive.
`diagnose_sofa_queue.py` prepared for MODEL-only zero-compute counterfactual after
all40freeze and actual selection; it cannot replace real availability scoring.
Embedded checkpoint vocabulary independently rechecked exactly against CMU replay
indices: `sofa-vocabulary-v1.json`. CPU metadata only, no new model inference.
Current C:free26.64GB, host free RAM~17GB. Package/lock metadata now match v1.2.9
(6521b38); runtime files unchanged. Current validation runtime is variable:
second vocal song accrued89.55s actual queue; later two finished much faster.
Do not describe this separator as uniformly real-time or infer timing from the
combined trial wall clock; original per-candidate queue/services are retained.

## Earlier SOFA contract and attempt provenance

**exec11661 COMPLETE**, prior local GPU received-only SOFA validation job:
`experiments/lyrics-alignment/.venv/Scripts/python.exe -X utf8 experiments/online-nus/replay_sofa.py --output experiments/online-nus/results/sofa-validation-v2 --reuse-completed experiments/online-nus/results/sofa-validation-v1 --deadline 1792288800`.
Plan frozen8b38ea7 `sofa-causal-plan-v1.json`: two right-context candidates0/.24s,
same unchanged CTCbranch/phone filter; exact10independent MulJam validation artists.
Actual16kreceivedPCM, <=6sacoustic/7sretainedhistory, global nativeframegrid,
full service including resampling/compute/tracking, independent queues, no future.
Original90468 completed8songs then failed on near-silent firstpacket ofmj398190;
allmelvaluesclampfloor, std0. Preserved originalpartial, no scoresread.
Amendment9cd97bd: only formerly fatal constant-melstd<=1e-8 branch emits blank,
nonfinite stillfails, allnormalinference unchanged. Contract62586 PASSED exactzero
and actual one-quantum3840sample packets, previous normalstream hashes unchanged.
`evidence/2026-10-16/sofa-stream-contract-v4.json`.
v2reuses exact8completed eventbytes/timings (old code would have failed ifguard
entered); source/model/input/event hashes verified, original provenance retained.
Only final2songs recomputed. No quality-based replacement.
All20predictions froze before`score_sofa.py --input experiments/online-nus/results/sofa-validation-v2`.
This selects minimum mean MODEL-CTM lineNLL only, never human timing fitting.
Selected regression completed in`results/sofa-causal-v2` after the PCM amendment;
all5predictions froze before human evaluation. Original v1failedpartial preserved.
Source snapshots forbid changed-source resume; preserve partials before newattempt.
No user reload or model acquisition needed. Continue from evidence afterward.

Source contract58121 PASSED after explicit TF32disabled (same1e-3tolerance):
maxCPU/GPUlogiterror1.049e-5, original/minimalCPU EXACT, both state loadsstrict,
unsafe globals EMPTY,101504298parameters. Original failure35488 remains frozen.
`evidence/2026-10-16/sofa-source-contract-v2.json`.
Stream contract10902 PASSED: replacing futurePCM after6s leaves earlier emissions
byte-identical; later outputs differ; direct same-window parityexact; <=7sPCM.
WarmGPUP95~20-22ms,500MBallocated, direct acousticage~.0055s versus.2455s.
`evidence/2026-10-16/sofa-stream-contract-v3.json`. Contract85410 failed only because
test reduced an empty first delayed-output array; preserved v1, fixed v2/v3.
These are protocol/source contracts, not accuracy or actualSpotify verification.

Teacher80038/trainer99342/cadence20971/control73143/dense69610 COMPLETE;
all15predictions frozen together before refs. Both dense heads and matched
pretrained control REJECTED overall; linear fresh03 alone passed.
New frozen plan1cb31ef `duration-phone-plan-v1.json`, normalized phone HMM and
mean-posterior prior correction. Fit COMPLETE4.77s, train64only, no new NN weights;
`results/phone-duration-v1/parameters.json`, SHA256
`2b9a452303a0fed8408e72bc631983263c64efd9382e9282a7f6ed36d0356ce9`.
Independent exhaustive HMM path check error1.39e-16 and future-prefix test passed;
actual received12s smoke1304 passed6candidates, no quality/reference scoring.
Validation86702 COMPLETE: all60frozen before MODEL-CTM scoring; selected unchanged
linear/rawCTC by NLL7.105 versus temporal/HMMprior8.272 and linear/HMMprior9.004.
`results/phone-duration-validation-v1/selection.json` SHA
`c8de2a3a57edc26d6835f6ca9111333b9a14f0292e32bf64554248b8fb7e7d91`.
Selected replay42801 COMPLETE/all5frozen before human scores; exact line choices
AND path masses reproduced every prior linear event. Still REJECTED overall.
`evidence/2026-10-16/duration-selection-v1.json`, `phone-duration-v1.json`.
Original HMM cadence control fdad386/exec64807 COMPLETE/all5frozen before refs:
coverage53.75/71.88/88.87/76.44/73.25%, precision80.55/93.19/98.99/90.44/91.31%.
Only fresh03 passes. P95actualservice17-18ms; acoustic readiness separately
~.27s. `evidence/2026-10-16/original-forward-cadence-v1.json`; REJECTED overall.
Oracle cb33b95/exec80240 COMPLETE: raw choices EXACT on all10heldout artists.
MODEL-VAD oracle blank reduces silver coverage49.31->44.80%, nonsung47.12->16.04%;
display gate coverage39.84%, nonsung6.09%. Offline/future teacher labels and
reused clocks, **not first-listen/latency evidence**. `phone-vad-oracle-v1.json`.
Decision: silence suppression alone does not fix drift; no new VAD training now.
New-model research: HF `pymaster/SingAlign` has54.1MBEnglish head plus380MBHubert,
CC-BY-NC-SA research weights, but linked GitHub source returned404 twice. Don't
assume compatibility or execute unknown code. `Silasimo/SOFA-combined` English
checkpoint has accessible upstream `qiuqiao/SOFA`; inspect/pin code/config,
inventory/assets/license and streaming context before bounded local acquisition.
SOFA assets now COMPLETE,exec42768, exact1,218,211,678bytes transferred and SHA
`f75a1722b06087d6152f538b8b2cab5205cb089d053cdcbc46d3e73d393fb6f8`.
Pinned HF03b84b6fddbd265d4f413db5441460df1cf775b5 and code9549c6a86d16019c817eefe4bb8183405da524cc.
Source/config inventory657,708bytes; checkpoint101,504,298inference parameters,
native44100Hz128mel/hop512/scale4, 40phones+2auxchannels. Safe metadata inspect
passed; no unsafe pickle fallback, no broad dependency install. Existing env
torch2.8.0+cu128, librosa/einops/lightning available. Source/stream contracts now
passed as above, acquisition plan80ab133; validation/regression now failed above.
All commands use existing venvPython. No simultaneous model/helper job.

Windows model lock `experiments/cached-alignment/results/legacy.lock`; native
helper/new bottleneck launchers also inherit Linux `legacy-linux.lock`.
The older original-HMM research launcher doesn't inherit it; check any live
WSL process before restarting an interrupted run. All current jobs exited0.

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
~3.36GiB after the new1.135GiBSOFAcheckpoint; no new audio. Current cohort output
cap2GiB; feature script checks after each8song batch. Preserve allfailed outputs,
recordings, models and receipts; keep large assets ignored. Check free space
before new heavy work; do not treat host free-space delta as project output use.
Creation-time inventory found11,389,286,594bytes of current new project files
(10.61GiB), INCLUDING downloads, before last feature batches. This is a conservative
current-files check, not a measurement of deleted temps/overwritten old files.
`experiments/online-nus/results/resource-inventory-20261016.json`; latestC:free
26,748,882,944bytes. Verify fresh allowance before any scheduling; lastcheck67%used,
Fresh inventory`results/resource-inventory-20261016-0823.json` found13,364,499,064
current new bytes INCLUDINGdownloads,12.45GiB; same deleted/overwritten limits.
C:free24,715,968,512bytes. Old account99%/52% no longer applies after switch.
Do not buy/use credits. Native Goal remainsACTIVE. Replay provenance now reads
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
