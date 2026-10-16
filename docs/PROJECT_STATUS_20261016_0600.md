# Spotifixer current state

Updated October 16, 2026. **Feature incomplete.** The first benchmark is complete;
reliable first-listen syncing is not established. Local cache integration is
implemented and controlled-browser verified.
Native Goal created, launched **2026-10-15 09:42:49 UTC (05:42:49 Toronto)**.
Work-period deadline renewed and clarified by owner: **2026-10-18 02:00:00 UTC
(Saturday October17, 22:00 Toronto)**, epoch1792288800. This supersedes the expired
October15 deadline and provisional Friday interpretation; preserve this absolute
deadline across resumes. Budget stops are unfinished checkpoints.
One agent; GPT-6.1 Sol / High / Standard requested; no paid services or rollout.
At launch: 44.1 GiB free on C:, GPU idle (RTX 4070 Laptop, 8188 MiB).
New-download cap 5 GiB; new-output cap 15 GiB. Current new downloads ~2 GiB.
Allowance tool at launch: 20% used, reset 2026-10-15 11:16:03 UTC. No automation
needed or created. Frozen overnight evidence preserved.

## Active continuation (05:44 UTC October16)

05:54UTC acquisition COMPLETE exec4460terminal0:74/74selected tracks,144,168,428
audio payloadbytes plus34,310,656headerbytes, metadata47,014,554bytes. All exact
identities/decoded durations/checksums present, no full TARs or outcome-based
replacements. Compactreceipt`docs/evidence/2026-10-16/muljam-cohort-v1.json`.
Cumulative downloads now~2.22GiB (no pretrainedweights added). Next ownedjob:
`python experiments/online-nus/prepare_muljam_features.py --deadline 1792288800`.
One CPUmodel, eight-song resumable batches,2GiBcohortoutput cap, no GPUjob/helper.
Full training feature grid is checked against VERIFIED decoded duration rather
than rounded original metadata; original metadata still bounds eligibility.

05:52UTC: all74selected exact track identities located in88complete TARindexes;
22,307memberheaders,34,310,656headerbytes. SelectedOpus bodies now downloading,
32+complete tracks; exact decodedduration/checksums before inclusion. Same owned
exec4460. No outcome-based replacements or fullarchive downloads.
Training/offline versus actualonline feature check caught max.5731 mismatch on
620readyCSDframes. UncompressedMFCC alone stillmax.5749; settingdither0 on both
RESEARCH paths solved it:max3.159e-6,median1.788e-7,P956.557e-7. Originalvendor
config and shipping completed-recording runtime untouched. Frozenpretraining
amendment`muljam-feature-amendment-v1.json`; no reference labels/quality outcomes.
Future-replacement contract repeated with deterministicconfig:220earlierframes
byte-identical, futurechanged, P95roundtrip25.58/25.31ms. Failedv1/v2/v3andpassedv4
parity outputs retained. Compactreceipt`docs/evidence/2026-10-16/muljam-preprocessing-v1.json`.
Trainer/replay nowchecks preprocessing identity; fixed decoder/evaluation code
implemented. Training still not started; wait for complete verified cohort.

Owner explicitly resumed; native Goal verified ACTIVE05:35:45UTC. Deadline still
SaturdayOct17at22:00Toronto. No new service/spending/account action. Usage tool
now8%with fresh reset1792146865; no credits used and no continuation scheduled.
Source checkpoint22e5188 preserved. One agent, no helper/GPU job running.
Owned acquisition exec4460 RUNNING: fixed74artistcohort from pinned HF ranges,
resumes existing headerindexes. At05:44UTC20,722,688headerbytes/audio0. Earlier
exec19224 stopped to repair hidden worker-failure reporting, not because an
observation timed out. Reproduced actual17.9MB UNSELECTED member hit overlysmall
skip bound and end-of-TAR1024byte tail failed1536byte request. Both fixed without
fetching those audio bodies; now error/cancel reporting immediate and bounded.
All failed/retriedindex state retained; no candidate or training outcomes yet.

Original feature exporter compiled. Received-only bottleneck v1 failed on valid
zero-ready-frame matrix (Kaldi requires0x0); failed source/log retained. Corrected
v2 compiled and real CPU prefix-invariance passed7.05s,12sdevelopmentaudio:
replacefutureafter7.2s; all220earlieremittedframes EXACT unchanged, laterfeatures
different. P95workerroundtrip23.43/23.09ms. Output
`experiments/online-nus/results/bottleneck-contract-v2/receipt.json`.
No lyrics/reference timestamps read. This is a protocol/causality test, not timing
quality. Model worker exited. New .gitattributes keeps*.sh LF; Git CRLF had broken
WSL Bash startup, reproduced/fixed; all12trackedBashsources normalized contentwise.

Matched CTC heads/trainer implemented, not yet trained. Independent synthetic
head checks passed: future replacement maxerror0, packet/full logiterror<=1.43e-6;
linear10280parameters/temporal90408. Frozen decoder plan before any new outcomes:
`muljam-decoder-plan-v1.json`, open-endedCTClog-sums, linepathmass.9 and recent
nonblankevidence.5/1.2s, no durationprior/hardcommit/futureaudio. Exhaustive small
graph path check (including repeated phones) maxerror1.11e-16. Python syntaxcheck
passed. Next: finish acquisition, verify identities/durations/checksums, extract
training-only bottleneck features, execute fixed3000step/30min perhead training,
verify CPU parity then freeze all10causal predictions before references.

## Owner usage break (05:35 UTC October16)

Owner stopped for usage and asked whether cloud is necessary before continuing.
Local4070 remains sufficient for the current bounded feature/head experiments;
quality/data access, not measured GPU exhaustion, are the present constraints.
No cloud/service/account/spending change made. Deadline remainsSaturdayOct17
22:00Toronto. Save checkpoint and pause native Goal for the owner's break.
Shipping source/package staysv129; latest completed browser86passed/2opt-ins,
helper33passed/1opt-in, real model recovery/capture receipts above remain valid.

New research plan frozen9370a57; transport amendment4d9b496. Official direct
mirrors both returned503 before any audio transfer. HF pinned repack metadata
matches all74 selectedtrack/artist/duration identities, but oldchunk_nr does
not map to its actual222TARs. Implemented bounded range-header index/resume;
no full archives fetched, no audio bodies fetched yet. Actual206range support
verified. Stopped owned acquisitionPID30580/exec79068 at owner's break; terminal1
after explicit Stop-Process, not a model/data-quality failure. Checkpoint:
222archive anchors,3056member identities,7complete archive indexes;
networkheader4,596,736bytes/audio0. Originalmetadata41,973,446bytes,
mirrormetadata5,041,108bytes, probes<32KiB; cumulative newdownloads~2.06GiB.
Resumable command:
`python experiments/online-nus/fetch_muljam_archive.py --deadline1792288800`.
Use proper space before epoch. Currentcommand enforces40minute invocation,
128MiBheader/512MiBselectedaudio limits and exactRange/member identity checks.
Four I/Oworkers are not agents/model jobs. Brief localreplace PermissionError
now has boundedretry. Completed/pending indexfiles preserved; no competingwriter.
No helper/model/acquisition job running. No continuation scheduled.

Training feature exporter implemented but NOT compiled/executed/verified:
`export_bottleneck.cc`, `muljam_features.sh`, `prepare_muljam_features.py`.
Python syntaxcheck passed. Next: finish bounded acquisition, inspect dataformat/
duration/integrity, compile/export original256dimfeatures with build.sh, then
implement matched linear/causaltemporalCTC training under frozen plan. Never use
offline feature outputs as evidence of received-only causal inference.

## Resumed work (05:18 UTC October16)

Owner explicitly renewed and clarified Saturday10pm. Same single agent/model constraints;
resource caps remain cumulative. Git clean at5d6e5d8, no owned helper/model job.
Owner resumed the Goal card; API now verified ACTIVE. Continue this same chat;
no second writer. Usage19% consumed, actual reset timestamp
1792127078. At04:26UTC usage reached78%; one same-chat local heartbeat is now
verified ACTIVE in the scheduler database for **2026-10-16 05:06:00 UTC**,
after the actual displayed reset05:04:38UTC. IDspotifixer-reset-checkpoint,
target thread01a13ef0-201b-78d3-a7b4-0141b193e239. Pause after it fires; no new
thread/writer, no credit used. At04:38UTC a fresh allowance check showed available
headroom; heartbeat then PAUSED and scheduler verified next_run_at=null. No
continuation is currently scheduled. This supersedes the older scheduling notes.

Automated extension reload + persistent browser restart check passed5.5s:
`local_sync/.state/reload-qa-1792124074644/receipt.json`. Actual unpacked extension
reload uses controlled Chromium DevTools Extensions.loadUnpacked; no user profile
or Edge debugging modified. Synthetic provider/helper input; after reload/restart,
no key/helper calls/capture/offscreen, saved estimates still highlight. Native
runtime.reload closed the headless test browser in two attempts; direct DevTools
reload worked. Preserve separate real Edge evidence; no universal hot-reload claim.
Original-weight forward sum v10 completed all five causal replays, frozen before
annotation evaluation. Coverage53.10/69.08/80.93/68.06/73.10%, precision79.53/87.35/
97.08/77.54/84.99%; none pass the frozen85%coverage+95%precision gate.
P95 IPC+compute+gating31-35ms, negligible pruning; wrong paths/abstention remain,
not compute backlog. Better than normalized-v7 but rejected for serving. Independent
brute-force epsilon-path and invariance checks passed for both weighting modes.
Receipt `docs/evidence/2026-10-16/weighted-forward-v10.json`; plan d16d9b0.
Newv128 fixes late provider arrival at a new track during explicit capture:
bounded12-second/384kB received-PCM buffer, epoch isolation, provider discard,
pause/seek/unknown-track clearing, expiry/restart fallback. Reproduced before fix.
Five packet-level regressions plus pending-track identity test pass. Real captured
CSD singing with a deliberately4-second lyric delay passed38.3s end-to-end:
first upload4.140s after play, first packetposition.997s, offset-.003s,19sreceived,
actual native model alignment6.37spipeline, cached highlight and helper-off replay.
`local_sync/.state/qa-1792124703184/browser-receipt.json`. Synthetic provider delay,
real tab audio/model; no claim of authenticated Spotifyv128 verification.
Earlier full suite exposed old stub compatibility (fixed with optional method);
fresh full suite84passed/2opt-ins skipped1.3min. Version-only manifest bump
followed; v128 actual extension reload/browser restart passed4.3s. Package
`artifacts/spotifixer-1.2.8-20261016-042732.zip`31,502bytes. Receipt
`docs/evidence/2026-10-16/v128-preroll.json`. No helper or model job remains after QA.
Next: investigate learning a transition/duration prior from existing model-generated
training alignments without using reference annotations. Frozen plan5983100,
`experiments/online-nus/transition-map-plan-v1.json`: default Kaldi MAPtau5 on
six silver training artists, two silver-validation artists; unchanged NN; paired
five-song causal regression outside adaptation. Implementedec7cca0. Training
completed5.52s,42,172teacherframes,3,236updatedtransitions. Independent closed-form
MAP verification passed, outgoing error<=5.97e-8, original acoustic payload retained
byte-for-byte. Silver-validation transitionLL/frame improved-.6931 to-.34994/
-.35023 on two fixed artists; this is not alignment accuracy. Initialv1write/read
was not byte-stable and correctly stopped at its guard; failed outputs retained.
V2 copies the original acoustic/prior bytes exactly and validates the written model.
Trainingreceipt `experiments/online-nus/results/transition-map-v2/run.json`.
V1 paired predictions completed, but graph hashes were identical. Compiler help
confirms compile-train-graphs defaults both transition/self-loop scales to0;
therefore the learned update was absent. V1 comparison is INVALID, not evidence
against adaptation. Preserved receipt's rejection field is superseded by
`experiments/online-nus/transition-map-correction-v2.json`, commit9bca2a6.
COMPLETED exec37567: `python experiments/online-nus/run_transition_comparison.py
--deadline 1792288800`. Ten paired original/adapted causal replays, exact archived
lexicons, samev10forward config, no references. Output
`experiments/online-nus/results/transition-map-causal-v2/`; explicit compiler
transition-scale1/self-loop-scale1, asserts original/adapted graph hashes differ.
Freezes all10predictions
before evaluation. Inspect this owned job before starting another heavy job.
All10 predictions completed and hashed before unchanged evaluation. V2 learned
coverage0/.50/9.06/12.75/10.70%, severe abstention, compared with original
52.48/67.83/85.01/72.90/68.18%. REJECTED for serving despite silver-likelihood
improvement. P95compute/IPC35-42ms; graph pairs differ as required. Receipt
`docs/evidence/2026-10-16/transition-map-v2.json`. No helper/model jobs remain.
Next: inspect annotation-free line/voice-mass diagnostics to separate path failure
from gate failure, then choose the next causal approach. Do not retune gates from
these evaluation-only references. Existing shipping completed-recording behavior
and original Fireflies cache remain unchanged. C:free30,754,504,704bytes at04:37UTC;
no new downloads in this period. No continuation currently scheduled.
Speech-only transition ablation plan55446a2/sourcefc7471a also failed allfive:
coverage7.40/45.33/60.80/64.06/45.54%, versus52.48/67.83/85.01/72.90/68.18%original.
Silence retained exactly,23,320teacherframes, original acoustic payload unchanged,
silver likelihood improved on both fixed validation artists. REJECTED; this
rules out merely removing the silence updates. Receipt
`docs/evidence/2026-10-16/transition-map-v3.json`. All predictions saved before refs.
New auxiliary-head comparison plan517e2d8: installed model23.3Mparameters has
pretrained output-xent logsoftmax over5448PDFs. Select it instead of sequence
chain output, no training or downloads. Extraction checks transition mapping/
weights and exact selected pretrained parameter values after serialization;
chain branch removed. Every causal graph must hash-identically to original
control fromtransition-map-causal-v2. Same gates/config/songs, predictions frozen
before references. COMPLETED exec33494: `python experiments/online-nus/compare_xent.py
--deadline 1792288800`. Output`experiments/online-nus/results/xent-head-v1/`.
All five predictions frozen then scored: coverage8.03/1.45/13.38/47.23/0%,
precision39.45/25.35/65.61/75.63/0%. REJECTED for serving. Identical graph hashes
and exact pretrained parameters confirmed. P95IPC+compute27-33ms. Receipt
`docs/evidence/2026-10-16/xent-head-v1.json`. No model/helper job remains.
COMPLETED exec69241: `python experiments/online-nus/compare_vocals.py
--deadline 1792288800`. Plan4ff8d79, implementation72fcaf8. Original NUS after
received-prefix vocal separation, paired raw1s cadence, memory5s. Existing
htdemucsGPU checkpoint only; seven-second past window; only newly received final
packet samples emitted; no future stem or playback delay. Three causal buffer
contract tests pass. Output`experiments/online-nus/results/causal-vocals-v1/`;
all10predictions freeze before scoring. One combined CPU/GPU model job, no helper.
All10predictions frozen before refs. Vocal coverage4.45/46.73/61.43/40.05/17.64%,
all worse than matched raw28.64/48.54/69.10/57.66/51.95%; nonsung highlights96-99%.
REJECTED. P95 totalservice205-343ms, peakGPU568,316,416bytes; cheap enough but wrong.
Receipt`docs/evidence/2026-10-16/causal-vocals-v1.json`. No owned helper/model job.
Next: frozen plan487d971 `experiments/online-nus/phone-head-plan-v1.json`:
linear base-phoneme head over frozen256-dim NUS bottleneck, teacher-only labels,
six training artists/two validation artists, fixed400-step AdamW recipe, then
unchanged five-song causal gate. Check PDF-to-phone ambiguity before ordinary
Kaldi export. Human references must never enter fitting or checkpoint selection.
PREPARATION COMPLETE exec85216: all5448PDFs map unambiguously to39basephones+
background, eight teacher artists only, original256-dim bottleneck features.
Feature inference82.46sCPU, no download. Fixed400-step linear-head training
completed.653sGPU after imports/load;10,280parameters,42,172trainingframes.
Selectedstep120 by mean CE on eval07/eval08 ONLY; finalCE1.179/1.248,
teacheragreement71.89/70.59%. This is silver-label agreement, not human accuracy.
Export3d10237 folds training-only standardization and expands40phoneme probabilities
to original5448PDFs. Actual full CPU model versus trained logits on100fixed
validationframes/allPDFs passed maxlogprob1.34e-5. Outputs/receipts under
`experiments/online-nus/results/phone-head-v1/` (training.json/export.json).
COMPLETED exec34135: `python experiments/online-nus/compare_phone_head.py
--deadline 1792288800`; five causal replays at.24s, unchanged original-weight
forward gate and graph, no references. Output`results/phone-head-causal-v1/`.
All five predictions frozen before references: coverage31.06/49.80/66.64/59.20/
65.78%, precision46.37/69.87/99.60/80.56/76.40%. REJECTED; silver agreement and
export parity do not imply causal timing accuracy. P95service24-28ms. Receipt
`docs/evidence/2026-10-16/phone-head-v1.json`. Trained head remains research-only.
No model/helper job running. Next: improve recovery in the working completed-
recording learner: durable bounded pending alignment queue and restart recovery
for newly queued completed captures, without rescanning/realigning historical
experiments or altering original caches. Test duplicate finish, one worker,
queue bounds, corrupt recording rejection, cache-only startup, process restart
and UI queued labels before another actual-model integration check.
IMPLEMENTED in current working tree (not yet released): one active/two pending
durable completions; hash/size/identity-validated restart recovery limited to
new ledger entries; at most3interrupted attempts; historical captures untouched.
Each retry preserves old model input/config/output in separate attempt paths.
State lock acquired before key creation, port binding before recovery. Linux
flock inherited by model children prevents competing inference after a Windows
helper crash. Queued UI label and status polling added. Test first reproduced
busy-discard failure. Helper33passed/1opt-in skipped; focused browser22passed.
COMPLETED exec3968: `python scripts/verify-sync-recovery.py
--capture local_sync/.state/qa-1792124703184/jobs/645a5ebc4ba3c76e89c2290f
--deadline 1792288800`: actual native model kill/restart on copied saved tab
capture, original attempts preserved, generated CTM must match original exactly.
PASSED12.29s: real helper killed during native NUS inference, restarted, exact
original CTM reproduced, PCM and previous attempt inputs unchanged. Four lyric
lines cached; source was a saved real-tab CSD capture, not new live Spotify.
Receipt`local_sync/.state/recovery-qa-1792127206956946800/receipt.json`.
Standalone stdlib runtime check PASSED6.75s, exactCTM, isolated-v129-check/.
Full browser suite84passed/2opt-ins skipped1.4min before the extra guards below.
Concurrent audio QA got noPCM and failed pause expectation; isolated sequential
rerun PASSED44.6s, qa-1792127399083/. It exercised pause/restart, close/reopen,
natural next-track finish, actual model/cache/highlight/helper-off replay.
The noPCM case revealed a real missing guard: pause after playback now cancels
even before the firstPCM, and8s of playing without received audio releases capture
with a retry message. Focused9tests pass. Updated full suite86passed/2opt-ins
skipped1.4min. Sequential actual-model QA PASSED45.4s, qa-1792127599386/:
capture/pause/restart/close/reopen/auto-next, native model, cache/highlight,
helper failure and helper/key-off persistent replay. Receipt
`docs/evidence/2026-10-16/v129-recovery.json`.
Packaged`artifacts/spotifixer-1.2.9-20261016-051454.zip`31,701bytes,12runtimefiles;
no model/audio/key. No owned helper/model/test job remains. Real Edge still needs
manual reload forv129; no user action needed for further isolated local work.
NextML: inspect bounded MulJamv2 training metadata and artist/test/license
separation before audio downloads. Pins: LyricWhiz0b66527ed2f7ade13944b43364de403f8d99e638,
MTG-Jamendo cafd8e20c265ed84f1e61f1c875327971f43a62f, downloaderreference
ALT-Preprocess d43b63aac4f11ba80ba30bff04beefbd86921847. Metadata is CSV
id,file,lang,start,end,wrd; official audio-low mirror supports per-file requests.
Only format previews read; no new audio or metadata files downloaded yet.
Owner clicked Resume after the interruption; native Goal verified ACTIVE again
at05:18UTC. Continue this same chat with the Saturday deadline. No user action
or extension reload is needed for the independent local training-data work.
MulJam inventory completed:41,973,446metadata bytes (40MiB), pinned checksums
under`experiments/online-nus/results/muljam-inventory-v1/`. All74official test
identities resolve to65MTGartists; only file identities interpreted, no human
test labels/text/times used. After exclusions/license/format checks:537eligible
training artists and10validation artists. No new audio downloaded yet.
Fixed cohort selected without outcomes:64training+10validation artists,1504/318
weak line crops,7469.04s training audio; one song/artist, normalized artist names
and full transcripts disjoint, all20prior benchmark artists excluded.
Plan`experiments/online-nus/muljam-ctc-plan-v1.json`: matched linear/causal-temporal
phoneme CTC heads on frozen NUS bottleneck. Metadata/selection scripts implemented;
next download the fixed cohort (256MiB cap) and export training-only features.
SOFA primary sources inspected, not downloaded: public English combined checkpoint
1,218,211,678bytes, noncausal deeply downsampled UNet and whole-input normalization.
No immediate causal-runtime advantage established; use existing bounded assets
for this iteration. Preserve original shipping model/cache and failed receipts.
v127 previously had77passing browser tests and an actual
capture/close/reopen/align/helper-off replay test47.1s. Real Edge v127 check can
wait for a manual reload; it is separate from controlled-browser evidence.

## Prior budget checkpoint (04:02 UTC October 16)

The owner's **02:00 UTC / 22:00 Toronto October15** deadline has passed. A runtime
interruption jumped the observed clock from00:3x to04:01; no new model experiment
was started afterward. This is an unfinished checkpoint, not Goal completion.
Native Goal remains active because the tool has no budget-checkpoint setter;
do not mark it complete/paused/blocked to represent elapsed work budget.

CURRENT SOURCE: **v1.2.7**, packaged as
`artifacts/spotifixer-1.2.7-20261016-040240.zip` (30,782bytes plus hash manifest).
Default browser suite **77passed /2opt-ins skipped**. Helper **27passed /1compiled
builder opt-in skipped** (builder separately passed earlier). Fresh standalone
actual-model QA **47.1s**, `local_sync/.state/qa-1792110639337/`: capture, close/reopen
view while recording, pause rejection/restart, auto-next completion, align/cache,
highlight, stop/restart, helper failure, then reload using extension timestamps
after actual helper termination and key removal from the isolated test profile.

v127 retains up to50 learned versions within2MiB in extension local storage,
validates exact track/text and <=100ms duration jitter, and replays without helper
or key. Audio, helper keys and session IDs are excluded. Worker restart, corrupt
entries, byte/count bounds and concurrent writes are covered. Missing lyrics
still require a provider; this stores timestamps with their supplied text for
matching, not a complete offline lyric provider. Existing helper caches preserved.
Closed views now release timers/observers and abort previous scroll handlers;
explicit capture retains the transcript needed to finish. Both defects reproduced
before the fix. scripts/start-local-sync.ps1 health-checked in native/cache-only
modes. Both stopped. **No owned helper, learner or test job remains running.**

Live Edge remains **v1.2.6**; real Fireflies cache replay and native Good Time
coexistence passed. v127 needs extension reload and refresh before its live check.
Browser left paused on Good Time with Spotifixer available. To import an older
helper-only cache into the new browser cache, run the helper once while opening
the matching lyrics. New learning still requires the helper and explicit capture.

Resource correction: old4.18MiB was the Windows venv redirector, not serving
Python. Corrected servingPIDverified benchmark:24.05MiB peak process working set,
.156s startup,15.0ms median lookup, unchanged cache/refused new recording. CPU
delta below counter resolution is not zero work. Receipt
`docs/evidence/2026-10-15/cache-cost-correction.json` supersedes those old fields;
originals remain frozen. C: has33,961,140,224bytes free (~31.63GiB), versus44.1GiB
at launch. Downloads~2.01GiB; total net growth~12.5GiB includes downloads, below
the15GiB output cap. No purchases, uploads, pushes, rollout or new automation.
The prior same-chat heartbeat remains paused; no continuation is scheduled.

Research rejections: normalized forward mass, explicit15/30s delayed partial
alignment and a soft known-duration prior all failed frozen causal quality gates.
Predictions were saved before references; no fitting from annotations. Fixed
duration prior improved one song44.04%coverage but worsened another58.61%; pure
duration-only baseline8-18%. All sources/results/receipts preserved. No failed
candidate is served. Optional annotation-free cached acoustic outliers remain
experimental; default structural checks and original Fireflies cache retained.

Recovery: start with this checkpoint, `local_sync/README.md`, and
`docs/evidence/2026-10-15/v127-checkpoint.json`. Next authorized period should first
verifyv127 in real Edge, then choose further first-listen work from the preserved
failures. Do not silently extend or reset the expired absolute deadline. Broad
first-listen objective remains unfinished; completed-recording cached syncing works.

## Earlier active checkpoint (00:29 UTC October 16)

Owner renewed work until **22:00 Toronto October 15 / 02:00 UTC October 16**.
One agent; one heavy job at a time. Caps stay cumulative. Native Goal exists;
runtime status fluctuated active/blocked across usage interruptions; owner explicitly
resumed work. Continue authorized work here; tools do not expose a resume setter.
Goal text has the old deadline; this file and owner's extension supersede it.
Do not declare completion or reset the extended deadline.

CURRENT: v1.2.6 ready;69browser tests pass/2opt-ins skipped.
27helper tests pass/1compiled-builder opt-in skipped (previously passed).
Default-model full capture/reload QA40.3s: local_sync/.state/qa-1792106289434/.
Optional annotation-free outlier profile full QA40.0s: qa-1792106957747/.
Production helper exec95349 stopped for QA; current exec18794 actual-model
capture/close-view/reopen/auto-next/reload test. No GPU job. Restart the production
helper after owned QA exits; same key/cache and deadline1792116000.
Owner reloaded v1.2.5. NEW live cache-only replay PASSED in real Edge: AZLyrics
51lines, visible Estimated sync label, paused2:44/line41, seek1:54/line25,
no capture invocation. Screenshot artifacts/spotify-v125-cache-status-20261015.png.
Found actual duration-jitter miss228.346 ->228.394; bounded adjacent-bin lookup
now tolerates <=100ms with exact track+lyrics, preserves old keys/cache bytes,
and rejects changed versions. Focused regression verified red then green.
Original Fireflies
cache is unchanged. The fitted risk gate below was REJECTED: fitting weights
from evaluation-only annotations violates AGENTS.md even with nested folds.
It was removed from serving before this QA. Preserve its evidence as a rejected
experiment, never claim it as accepted quality evidence. Candidate code/profile
moved under experiments/cached-alignment/; rejection receipt is
docs/evidence/2026-10-15/risk-rejection.json. Serving retains structural checks.
Native Goal active at22:57UTC. Allowance has reset (1%used; next reset beyond
deadline); prior one-off same-chat heartbeat was verified for23:59UTC, then paused
because manual continuation and actual reset made it unnecessary. No reset credit
used, no competing writer. Keep current extended deadline across all resumes.
Annotation-free agreement batch completed16/16,143.91s including21.40s shared
load, peak GPU1.012GB. Disjoint-interval rule barely changed precision
97.1089% ->97.1279%, coverage90.9734% ->90.8896%,20 ->21 missed. Not integrated:
extra dependency/compute is not justified by0.019 percentage points. Result:
cached-alignment/results/agreement-evaluation-v1/. Predictions frozen before refs.
Stable causal progress floor12words/1.5s was rejected: Jam01 improved31.76%
to51.40%, but fresh08 collapsed73.08% to3.56% after a wrong commitment.
All five paired runs retained under online-nus/results/*-fulllex-*-v6/.
Annotation-free bottom5% acoustic ranking: precision97.11% ->97.94%, but newer
cohort coverage84.53% fails; not the serving rule. Frozen standard Tukey outlier
criterion with same5% cap then passed all cohorts on18songs: pooled90.12%coverage,
97.85%precision,33/754missed vs24baseline. Original8:92.68%/99.41%; next8:
86.56%/95.87%; two newly selected artists93.10%/98.83%. References evaluation
only after all predictions frozen; no fitted weights. Gain mainly one old hard
song; new2 is a tiny test, now inspected, pretraining overlap unknown. Optional
--acoustic-outliers profile; default remains structural. Library matches all
frozen decisions exactly: cached-alignment/results/acoustic-outliers-library-v2/.
Two new songs downloaded10,148,864bytes; cumulative downloads~2.01GiB below5cap.
COMPLETED: direct-eighteen-v1 native CPU and container-eighteen-matched-v1.
Matched18-song quality metrics agree;275.48s vs275.56s, no speed gain claimed.
Optional outlier profile90.1164%coverage/97.8470%precision,33/754missed; all
frozen cohort gates pass. Different CTM bytes preserve scored metrics.
Isolated-source Python -S real-model check passed3.33s without research modules,
vendor tree or container invocation. Native full capture/auto-next/cache/reload
QA qa-1792108552885 passed40.3s, model pipeline7.51s. No model job remains.
New extracted runtime local_sync/.state/cpu-runtime-v2/
944,737,157bytes plus417MB archive; uses host Ubuntu24.04 libraries, no Singularity
during inference. Runtime-v1 prototype and failed direct-csd-v1 preserved. V2
added dynamically loaded MKL VML libraries after a safe loader failure.
Direct CSD same recorded input completed5.04s and CTM/L.fst hashes match original;
feature/acoustic score hashes differ; completed matched regression above validates
the selected explicit backend. Python -S confirms no third-party Python import.
CORRECTION: original4.18MiB memory figure measured the Windows venv launcher,
not the serving process. Original benchmark-v1 preserved, memory/CPU invalid.
Corrected cache-only benchmark-v2 verifies HTTPservingPID==ownedPID;25requests,
startup.156s, median15.0ms, peakWindowshelper24.05MiB. CPU below counter resolution,
cache unchanged, new recording refused. v1.2.6 adds an independent view beside native lyrics and
skips provider-timed songs. Package artifacts/spotifixer-1.2.6-20261015-235926.zip.
Compact receipt docs/evidence/2026-10-15/standalone-and-v126.json.
Owner reloadedv126; live Edge cache-only replay again passed. Good Time has an
enabled native Lyrics control: native60-line panel and explicit Spotifixer view
coexist; closing/reopening Spotifixer preserves native panel. Recording stayedoff.
Screenshot artifacts/spotify-v126-native-entry-20261016.png.
Forward mass candidate frozen d546da1 passed independent brute-force path tests,
but all5causal comparisons failed quality: coverage27.85/43.36/58.47/56.64/57.86%,
precision54.51/58.28/77.49/65.38/79.30%. P95IPC+compute+gate30-35ms with no backlog;
latency is not the limiting factor. All predictions frozen before refs; no fit.
Rejected for serving; docs/evidence/2026-10-15/forward-v7.json. Sources retained.
Received-prefix word alignment with explicit0/15/30s playback delay was frozen
bf19e57; all15predictions saved before refs. At15s eval05 reaches94.14%coverage/
98.58%precision, but jam01 is18.20%/26.64%, fresh08 is80.72%/82.93%. Neither
delay passes across5songs; wrong lyric paths survive extra context. Not integrated.
This is causal packet replay with delayed heard-clock quality, not live buffering.
Actual model IPC/compute/queue and acoustic prefix lag are reported separately;
source word alignments use original Kaldi metadata, no annotation boundaries.
Receipt docs/evidence/2026-10-15/delayed-v8.json; four causal replay checks pass.
Known-duration soft prior frozenf7b65c8 failed all5quality gates: jam01 improved
31.76% ->44.04% but fresh08 worsened73.08% ->58.61%. Plain word-proportional clock
baseline only8-18%coverage. No weights fitted; no serving integration. Receipt
docs/evidence/2026-10-15/timeprior-v9.json. v1.2.7 fixes detached lyric timers and
duplicate scroll handlers (both reproduced red then green), retaining metadata
for explicit capture while the view closes. Focused37checks pass; full QA active.
Added simple scripts/start-local-sync.ps1; cache-only launcher health verified
on separate43129 then terminated, listener closure checked. Native startup next.
Next: finish lifecycle QA, commit/package, verify helper launcher, then continue
before02UTC. Broad Goal remains unfinished.

- Implemented exact indexed NUS pronunciation lookup in local_sync/fst_index.py;
  one-time 134,547,312-state index took 8.65 s, 1,076,378,624 bytes. Model/source
  remains unchanged. Index: experiments/online-nus/.build/lexicon-index/.
- Root field search was repeatedly copying 52 MB; making it contiguous once cut
  exact song extraction 5.88 s -> 0.19 s, with identical subset SHA-256. Four
  structural tests cover weights, epsilon cycles, large sorted states and failure.
- New local_sync/fast_nus.py + shell adapters avoid mutable vendor outputs and
  preserve all original word pronunciations. Full-model cached regression:
  old eight 93.3524% coverage / 99.2336% precision, 15/358 unacquired;
  second eight 88.5329% / 94.9108%, 5/293. All words retained, no conversion fails.
  Timings differ slightly from old front end; these are not byte-identical CTMs.
- Eight-song times 144.37/160.01 s versus prior 443.19/338.01 s. Largest Linux
  child RSS 174520/175528 KiB; Windows preparation peak ~335 MiB, measured
  separately. Receipts: cached-alignment/results/fast-indexed-{eight,fresh}-v3/.
- Helper defaults to indexed backend; --aligner legacy preserves the old path.
  Fresh real captured CSD -> indexed model -> cache -> highlight test PASSED in
  40.1 s; align pipeline 8.31 s. QA: local_sync/.state/qa-1792089390695/.
  Compared source clip previously needed ~370 s with legacy; this is illustrative,
  not a controlled same-recording timing comparison. Twelve helper tests pass.
- Online NUS negative runs preserved: fulllex baseline 34.6% measured / 48.7%
  zero-compute oracle; smalllex/duration v3 15.4%, not integrated. V2 diagnostic
  was stopped at 113 s because full-lattice probes were superlinear; child exit
  verified. V3 active-token cost probes are bounded by current search state.
- Recency v5 self-check passed. Fulllex memory5 causal Jam01 run completed:
  31.76% coverage/precision, 28/42 missed, RTF .0654, delivery P95 38 ms/max54 ms.
  This removes compute backlog but acoustic tracking still fails; not integrated.
  Receipt: online-nus/results/jam01-fulllex-memory5-v5/. No model job remains.
- Owner reported current extension broken, prioritized compatibility diagnosis.
  Git HEAD a0c6b78 is v1.1. Signed-in Edge opened successfully via computer use.
  Actual Fireflies footer: disabled lyrics-button, no native lyric panel; v1.1
  waits for an open native panel and therefore cannot start. Album-linked footer
  title also mismatched sync identity; fixed in content.js.
- Independent fallback button/panel implemented for disabled lyric control.
  Twenty-one content/real-worker regression tests passed, including lifecycle,
  closing during fetch, footer replacement and album-linked identity.
  Owner loaded current checkout and refreshed Spotify. Live button/panel verified.
- Provider failure traced: Lyrics.com Fireflies page explicitly has no lyric body.
  Added metadata-checked LRCLIB plain/LRC source and owner's requested raw-HTML
  AZLyrics fallback. Source headers/body validated; remote markup rendered as text.
  Sequential LRCLIB requests persist Retry-After; 429 occurred in headless QA.
  AZLyrics raw HTTP and REAL signed-in Edge extension fetch/display PASSED at
  19:06 UTC (normal Spotify tab). Headless extension fetch redirects to b.azlyrics.com
  and fails; opt-in network test accurately remains failed, not bypassed.
  User loaded current checkout and refreshed twice. No further reload needed now.
  Live screenshot: artifacts/spotify-azlyrics-live-20261015.jpg (cropped header).
- Current default suite: 54 passed, 2 opt-ins skipped. Twelve helper tests pass.
  Fresh latest-code captured CSD -> indexed alignment -> cached highlight passed
  again in 39.3 s. Receipt: local_sync/.state/qa-1792091208986/.
- First real Edge capture FAILED safely (0 s / 3 s accepted across attempts),
  due to clock mismatch; non-silent PCM exists, so capture itself works. Four
  failed local jobs preserved in local_sync/.state/jobs/. Normal player paused.
  20 received DOM clock samples in .state/spotify-clock-jitter-20261015.json
  prove the range attribute updates at ~1 Hz, ~1 s ahead of displayed time.
  Current animation duration is 1000 ms; previous clock reader treated its future
  animation endpoint as current time. This invalidated recording after 3 s.
- Fixed clock to account for advertised animation interval and interpolate only
  from received endpoint updates; stale clock abstains. Fixed natural next-track
  completion by flushing the partial tail before metadata reset and trimming
  model input at old track duration/offset. Missing audio / seek-to-end still fails.
  Packet traces + capture-failure receipts added for future live diagnosis.
- Fourteen helper tests and two focused clock/worklet tests pass. Fresh ACTUAL
  singing capture -> automatic next track -> indexed model -> cache -> replay
  highlight passed in 38.8 s. QA: local_sync/.state/qa-1792091873734/.
  This controlled test is not proof the corrected clock works on real Spotify.
- REAL signed-in Edge Fireflies capture now PASSED with v1.2.2. Job
  local_sync/.state/jobs/ffba1078c056b4171d8fd6eb/: 229.336 received seconds,
  offset -0.787 s, automatic next-track tail flush, 31.99 s indexed alignment,
  48/51 lines supported (three abstentions), cache persisted. Audio stays ignored.
  This is completed-recording syncing, not first-listen prediction.
- Actual Spotify replay loaded the cache, highlighted line 3 at 0:34, line 7 at
  0:44, held line 7 while paused, sought to 1:54/line25, resumed to 2:37/line40.
  Player left paused at 2:37. Source AZLyrics, no provider timestamps entered model.
  Independent LRCLIB evaluation: 39 exact monotonically matched whole lines of
  51 predicted / 45 provider lines. Median absolute start difference .193 s,
  nearest-rank P95 1.113 s, max1.587 s. This is provider agreement, not manually
  annotated accuracy; unmatched lines are not credited. Receipt in that job:
  provider-agreement-v1.json; script cached-alignment/provider_agreement.py.
  Screenshots artifacts/spotify-cache-{live,highlight}-20261015.jpg.
- Owned persistent helper NOW exec session 7667, python -m local_sync.server
  --deadline 1792108800, default ignored state and localhost port 43128.
  Old helper session33036/PID1324 stopped before archive QA; QA helper cleaned up.
  User completed reload and capture invocation. Saved key unchanged, never printed
  or inserted in runtime source. No further user action is currently needed.
  Caution: Home on Spotify's range input changes DOM but does not commit a seek;
  use real Previous control or progressbar click. Initial Home attempt was rejected.
- Matched cumulative v5 baseline completed: Jam01 17.96% coverage/precision,
  34/42 missed, RTF .3012, delivery P95 .441 s/max .970 s. Finite memory5 helps
  versus this matched run (31.76%) but still fails quality; neither integrated.
  No GPU/model job running. Receipt: online-nus/results/jam01-fulllex-cumulative-v5/.
- Owner authorized short local commits. 6071eeb adds local sync/provider fallbacks
  and reproducible experiment code; d10e16e fixes recording clocks/track endings.
  Preserve other dirty work and ignored evidence. No pushes or public rollout.
- Compact lossless pronunciation archive built and verified: all134,547,312 states,
  207,299 words, 417,256,912 total serving bytes versus ~5.26GB source+index.
  local_sync/.state/lexicon-archive-v1/, builder cached-alignment/
  build_pronunciation_archive.cc, reader local_sync/lexicon_archive.py.
  Three real lyric-set subset FSTs are byte-identical to indexed originals;
  verification: online-nus/.build/archive-verification-v1/verification.json.
  Four archive unit tests plus opt-in compiled builder roundtrip/shared-state
  refusal pass. Actual CSD model run archived-csd-v2 reproduces
  old QA's L.fst and CTM SHA exactly; 9.53 s, Windows prep peak66,285,568 bytes
  vs329,936,896 indexed. Linux largest child134332KiB (separate measurement).
  Archived Fireflies run reproduces the real indexed CTM SHA exactly; Windows
  prep peak74,285,056 bytes versus334,610,432, child142796KiB separately.
  Default now auto-selects the prepared archive, with explicit indexed/legacy
  options retained. Production helper restarted with archived backend, key/cache
  preserved. No model job remains. Reader checks index/core and per-block CRC.
- Fresh archive QA caught an empty-tail/full-final-packet acknowledgement race:
  qa-1792093233927/ kept capture but never called finish. Interrupted safely;
  all owned test descendants stopped. Boundary now waits for existing drain even
  with zero tail bytes. Regression verified red on old code, green with fix.
  New actual-model/default-archive auto-next roundtrip passed43.1s, QA
  local_sync/.state/qa-1792093430366/. Full suite57passed/2opt-ins skipped.
  Paused-to-playing unchanged range value no longer jumps backward1s; focused
  animated-clock regression passes. These fixes are v1.2.3, commit0a07750.
- Short local commits so far: 6071eeb, d10e16e, b9d6d7d, 0a07750. Archive/evidence
  checkpoint follows. No competing writer or GPU job. Next independent work:
  measure alignment-risk signals using acoustic per-frame likelihoods; the
  installed Kaldi aligner exposes --write-per-frame-acoustic-loglikes. Current
  structural support checks are not calibrated confidence. Keep research separate
  until a measured quality improvement justifies changing predictions.
- Completed opt-in per-frame acoustic score instrumentation; CSD CTM unchanged.
  Frozen risk plan/config commit b54c6f9. 16-song archived acoustic batch completed
  in293.31s; scores/features use no annotation inputs. Results:
  cached-alignment/results/risk-acoustics-sixteen-v1/.
- Four outer artist folds, three inner folds, L2 logistic C=.1 with exposure
  weights: baseline90.9463%coverage/97.1124%precision/20unacquired vs nested
  gated88.4931%/98.4262%/32. Nonsung predicted164.47s ->35.29s. Frozen95%precision
  and85%coverage gate passed; inspected regression data only. Some songs remain
  poor (fresh08~91.4%precision), so this is not general release validation.
  Receipts risk-nested-v1 (initial), risk-nested-v2 (same result plus bootstrap
  and final candidate model). Paired artist bootstrap precision delta95%interval
  [.00256,.03140], coverage[-.04606,-.00843], descriptive16-song sample.
- Final candidate fit only after outer predictions frozen; group-OOF selected
  threshold .8. Tiny stdlib local_sync/alignment_risk.py reproduces research
  features within2.3e-16. Actual captured CSD retains all4lines, scores .925-.985.
  Four research and two runtime risk tests pass. Candidate NOT integrated yet.
  Active actual captured Fireflies acoustic-score run execsession noted in tool
  history, output cached-alignment/results/acoustic-score-fireflies-v1/. Next:
  inspect risk decisions/provider agreement, integrate only if warranted, retain
  all original caches/results and report confidence limitations.
- Extension v1.2.3 runtime ZIP produced:
  artifacts/spotifixer-1.2.3-20261015-194734.zip + hash receipt, 27,689 bytes.
  Next usability issue: replaying a local cache still requires starting capture.
  Plan read-only cache lookup on lyric attachment, with no recording or user
  toolbar gesture; keep explicit capture only for learning. Not implemented yet.
- Automatic cache lookup now implemented through authenticated POST /cache,
  no session creation or cancellation, no capture/audio context. Client observes
  late duration metadata specifically, with no playback polling for plain lyrics.
  Sender/key/input/race tests pass. Cached popup explicitly says recording is off.
  A test fixture accidentally returned lyric HTML for localhost; it now passes
  real helper fetches through. Existing-cache replay PASSED in5.0s with no capture
  or inference. Full fresh capture/auto-next/cache/reload QA still being repaired:
  stop handler must retain its original tab ID after offscreen stopped clears it.
  Fix applied; current fresh run exec65986. All earlier failed receipts preserved.
  Reused-QA logs now get unique names; existing helper.log files are preserved.
- Edge extensions internal page is blocked by browser-tool URL policy; no bypass
  attempted. User completed reload. Spotify site interaction is available.
- Downloads still ~2 GiB. New index adds ~1 GiB output; free C: ~38.4 GiB at 18:53.
  Latest allowance check 1% used at 18:59, reset 2026-10-15 23:58:50 UTC; no continuation
  automation created or needed yet. No paid/cloud/upload/push/rollout/credits.

## Prior work-period checkpoint (17:41 UTC)

**Historical checkpoint; owner renewed the deadline to 20:00 Toronto in the launch header.**
No paid API/cloud, uploads, pushes, public rollout, credits or schedule were used.
One agent throughout. No continuation schedule was needed or created.

- Implemented local cache feature: root sync-*.js / popup.js / playback-clock.js,
  manifest 1.2.0 and local_sync/. First listen stays plain; only completed local
  recording generates later-listen timestamps. Native lyric panels keep priority.
- Full browser suite: 39 passed, model test opt-in. Latest relevant checks: five
  passed (manifest, pause/seek, bad-state fallback, idle polling, stale replies).
  Eight helper/converter and eight online mechanics tests pass. Pip check passes.
- Actual fresh Chromium capture -> local NUS -> generated cache -> highlighting
  passed, including interrupted-recording restart, stop/restart and helper failure
  release on track change. Current-code cached replay also passes. Controlled
  50 ms sampled continuous CSD replay: 90.91% coverage, 100% predicting precision,
  0/4 missed lines; conditional acquisition P95 154 ms. This is a tiny controlled
  cached test, not live Spotify or first-listen quality. Receipts:
  local_sync/.state/qa-1792084672284/. No Spotify tab was open in connected Edge.
- NUS ideal cached replay: 93.36% coverage / 99.23% precision on eight old songs
  (15/358 unacquired); 88.54% / 94.90% on eight fixed additional artist groups
  (5/293 unacquired). All lines retained. Normalizer reproduces old score exactly.
  Source and results are versioned under cached-alignment/results/*/normalized-v2/.
- Weak-supervision adaptation v2 (14.2M parameters, 609 training crops, 600 steps)
  improved silver validation loss 1.5596 -> 1.5293, but raw causal quality remains
  poor. V3 (85.1M parameters, 2400 steps) overfit; no checkpoint selected. Trainer
  reads plain lyrics and NUS model timings, never reference annotations.
- Turbo causal FIFO replay failed (0.25%/1.02% on two dev songs; RTF ~1.42–1.45,
  93–113 s max delivery delay). Last offline singing-CTC/separation alternative
  scored 82.58%/86.30%, with 32.10/30.11 s compute excluding shared load. Neither
  replaced the default. First-listen gate (85%/95%/<2 s P95) is unmet.
- Legacy helper is heavy: ~13 GB RAM and WSL dependencies; one 19 s captured clip
  spent ~370 s in the cold pipeline. Economical general deployment is unsolved.
- Runtime-only package (12 files, 22,201 bytes), verified against source hashes:
  artifacts/spotifixer-1.2.0-20261015-172442.zip (+ JSON hash manifest).
  Setup: local_sync/README.md. Results: docs/LOCAL_SYNC_RESULTS.md.
  Compact evidence: docs/evidence/2026-10-15/summary.json.
- All owned GPU/model jobs and QA helper services completed/stopped. No owned job
  needs resuming. Preserve ignored weights, audio, receipts, and prior dirty work.
  Downloads ~2 GiB (<5 GiB cap); net disk growth ~5 GiB (<15 GiB output cap).
- Owner has renewed the work period. Priorities: first-listen
  compute/load shedding and acoustic tracking; lighter cache helper/uncertainty;
  real signed-in Spotify verification and native unsynced panels. Do not mark
  Goal complete or repeat the completed negative runs as a stopping milestone.

## Owner's intent

Own the full feature and choose/execute next steps without milestone prompts.
Deliver useful syncing plus genuine, measurable ML/SWE depth. See root
[AGENTS.md](../AGENTS.md) for authority and constraints. The owner uses GPT-6.1 Sol,
High reasoning, Standard speed, one agent, with limited subscription allowance.

## Existing evidence

- **Input:** two exported 30-second Spotify captures verified non-silent mono
  16 kHz PCM and packet reconstruction. This establishes the tested capture path,
  not accurate model sync. See
  [streaming-input/RESULTS.md](../experiments/streaming-input/RESULTS.md).
- **Offline:** AutoLyrixAlign placed 102/114 line starts within 250 ms on two full
  music mixes, with occasional large errors. Nine aligners/baselines were
  exercised in earlier experiments; none was trained here. These small offline
  results are not first-listen evidence. See
  [SINGING_MODEL_RESULTS.md](../experiments/lyrics-alignment/SINGING_MODEL_RESULTS.md)
  and model inventories for checkpoints.
- **Streaming:** Whisper base.en plus lexical tracking, 10-second windows and
  2-second updates, achieved **16.86% correct-line coverage** on eight additional
  songs; 294/358 lines were never stably acquired. Inference p50/p95:
  0.408/3.422 s; delivery delay including backlog: 0.455/7.543 s. Tests and
  independent numerical audits passed. See
  [MORNING_REPORT.md](overnight/MORNING_REPORT.md) and
  [streaming-alignment/](../experiments/streaming-alignment/).
  Those eight songs have now been inspected.
- **Diagnostics:** removing all compute delay artificially raises the frozen
  predictions only to 23.33%. Perfect sampled line labels reach 66.63% at
  2-second updates and 95.51% at 250 ms. These are reference-assisted or
  counterfactual diagnostics, not model improvements. See
  [streaming-diagnostics/README.md](../experiments/streaming-diagnostics/README.md).

## Current judgment, open to revision

Investigate directly using the known lyrics and updating frequently. Incremental
CTC with cached Wav2Vec2/MMS is a plausible experiment, not a required architecture.
Existing Whisper filtering may discard words, so the weak score does not isolate
acoustic-model quality. Audit failure causes; don't repeat the full completed
Whisper sweep or assume CTC succeeds.

Then choose and execute subsequent work from evidence: better tracking,
acoustic/preprocessing changes, warranted fine-tuning, latency optimization,
integration, or an explicit delayed/cache experience. No particular algorithm is
mandatory. The broad feature outcome is the deliverable, not one more benchmark.

## Environment and recovery

- Checkout: C:\Users\danie\OneDrive\Desktop\Spotifixer-Extension. Last observed
  branch: experiment/lyrics-alignment; verify Git status and preserve all changes.
- Python: experiments/lyrics-alignment/.venv/Scripts/python.exe. Last measured
  hardware/software: RTX 4070 Laptop, 8188 MiB; Torch/TorchAudio 2.8 + CUDA 12.8.
  Cached weights/data are ignored; a fresh worktree omits them.
- Browser checks: `npm test` (Playwright). Relevant Python tests live beside
  experiments. Run meaningful checks for changes.
- First-night STATE.json, RUN_LOG.md, MORNING_REPORT.md and frozen results are
  historical evidence. Do not rewrite them to resume the broader feature.
- Recheck actual process identity/artifacts before launching jobs. This update
  launched none. During execution, replace this note with owned jobs, output
  paths, exact resume commands, decisions and the next action. Keep it compact.
