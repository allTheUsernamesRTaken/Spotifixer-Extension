# Spotifixer current work period

Updated2026-10-17T10:30Z. **Feature incomplete; native Goal ACTIVE, verified10:09Z.**
Owner continued after a reset; earlier usageLimited controller state did not
prevent the new authorized turn. Do not end an active build because of that
historical flag. Previous chat stays paused. Start2d7b623; latest implementation
checkpoint lineage includes5528136; actual repository HEAD is authoritative.
Authority: [AGENTS.md](../AGENTS.md).

- Deadline **October17 2026 22:00 Toronto = October18 02:00Z,1792288800**.
  Preserve a resumable checkpoint then; unfinished is not success.
- One agent/one heavy GPU job. Scratch primary, pretrained control required.
  Preserve code/audio/weights/receipts. Large assets ignored. Old storage caps
  removed; C had6.12GB free at10:27Z. Preserve5GiB operating headroom.
- Local laptop sufficient for current fits. No paid run, upload, push or rollout.
  First paid cloud run needs an approved maximum charge and total ceiling.

[SOFA closure](PROJECT_STATUS_20261016_SOFA_CLOSED.md) stays archived.
Detailed history: [00:20](PROJECT_STATUS_20261017_0020.md),
[02:02](PROJECT_STATUS_20261017_0202.md), [06:23](PROJECT_STATUS_20261017_0623.md),
[07:16](PROJECT_STATUS_20261017_0716.md), [07:33](PROJECT_STATUS_20261017_0733.md),
[08:45](PROJECT_STATUS_20261017_0845.md), [10:14](PROJECT_STATUS_20261017_1014.md).
Historical future commands are not current authority.

## Current owned work

Both full-encoder phone arms completed2000updates. Serial batch PID34628 /
exec77291 and pretrained trainer PID19208 have finished. Read-only resource
monitor PID39224 / exec98908 also completed1111samples. Original
safe284storage stop and resumed batch receipts retained in
results/phone-encoder-pair-completion-v1. Serial fit minimum observed free
space6.727GB; this does not establish the cause of the earlier transient drop.
Keep large CPU evaluations separate from a full-encoder GPU fit.

**One GPU job: matched harder-accompaniment onset fit PID43924 / exec49975**,
output experiments/streaming-pilot/results/nus-phone-onset-hard-v1. Explicit
trainer fork train_phone_onsets_profile.py preserves original source/trainer.
Same own dense3250parent/fresh seeded onset head, NUS labels/audit/backgrounds,
crops/RNG/loss/optimizer/2000schedule as original onset1000. Only training overlay
profile changes clean/+5/0/-5 to clean/0/-5/-10dB relative to crop RMS floor.
steps2000/eval100/stop1000/max1200s/deadline1792288800. Verified500clean phone
55.73%/onset AP.5144; intermediate loss is not a quality result. Original-profile
preflight reproduces all four losses, gradient norm and records bit-for-bit;
harder-profile preflight finite norm5.60. No new GPU job until this one stops.

Real-mixture onset pilot23372/exec9620stopped100,194.26s/85.5MB, preserved at
results/onset-mixture-scratch-v1; frozen full/inference copies onset-mixture-100-v1.
Dev gap voice false38.98→18.70%, but dense silence on weak sung positives10.39→
26.01%. Actual jam01coverage3.27%/precision6.51%,41missed,8.83s false gap display;
parent4.95%/7.50%,40missed,19.21s false gap display. Hold this loss/data stage.
[100review](evidence/2026-10-17/onset-mixture-100-and-oracle-review-v1.json).

Original onset fit stopped1000for review,375.43s/69.3MB peakGPU; fixed2000schedule
not complete. Original full resumable checkpoint retained. Frozen1000export at
results/phone-onset-1000-v1/inference.pt preserves all model tensors/contracts
bit-for-bit, removing only optimizer/RNG payload. Frozen300/initial remain.
Clean onset AP.0396→.5607, point.5precision72.61%/recall26.14%; dense phone55.17%.
Actual1000learned replay repeated after an unestablished runtime anomaly:
initial cold24.95s/RTF1.250/P95queue81.82s/0coverage retained; repeated cold2.20s/
RTF.116/P95queue0 gives4.95%coverage/7.50%precision,40missed. Fixed matched arm
3.29%/3.83%,40missed,RTF.100. Raw acoustic/onset/time arrays bit-equal across all
three, source/config/model hashes equal. No useful highlighting established.
[Frozen1000control and slow replay](evidence/2026-10-17/learned-onset-hmm-1000-control-v1.json).
The300control remains3.85%/4.66%learned versus4.38%/4.77%fixed, both failed.
[Frozen300control](evidence/2026-10-17/learned-onset-hmm-300-control-v1.json).

Independent-head control PID20776 / exec27708also stopped300, both its actual
replay and shared300yield0coverage/all42missed. Matched final sampling/noise/Torch
RNG, crop/label records, target counts and optimizer LRs verified. No early cure.
Both encoder synthetic-overlay jobs48026/95420completed, exact4input chains match.
[Head-control result](evidence/2026-10-17/nus-human-phone-head-sharing-300-v1.json),
[encoder robustness](evidence/2026-10-17/full-encoder-phone-2000-robustness-v1.json).

Crossed ORACLE diagnosis on59source-safe4s NUS dev crops (9272sung frames):
exact human-phone occurrence tracking82.55%clean→51.19%with fixed-5dB accompaniment.
Oracle emissions/model transitions restore99.48%; model emissions/oracle
transitions75.80%. Mixture100worsens clean79.92%/overlay37.75%; overlay PCM,
augmentation/query hashes match. This identifies an acoustic weakness under this
synthetic control, not exact lyric highlighting or proof about natural mixtures.
Full clean SAMF-18(the longest accepted dev recording,206.246s) with exact
represented human-phone query and240ms cached model packets:77.98%occurrence
accuracy, mean11.625phone position error; oracle emissions99.02%. No graph reset
within recording/recovery/display gates, excluded source events masked. Unknown
frames not counted as gaps. Three diagnostic packet/oracle sanity tests pass.
[Frozen diagnosis and source archive](evidence/2026-10-17/onset-accompaniment-oracle-diagnosis-v1.json).

Next: freeze harder1000and compare to original1000on matched synthetic diagnosis
and all five exposed received regressions with unchanged tracker/display gates.
Inspect actual availability/abstention/gaps/drift and fixed selectivity, not just
clean AP. No confidence/blank-bias sweep. No data-scaling result claimed yet.

## Data and source authority

MUSDB human-author sections:74train songs/50artists,16dev/10artists;
4.643h music/2.480h text,1254text+635gap crops. Coarse3–12s sections are not exact
sung-line boundaries. Original studio vocals provide a weak activity proxy;
mixtures alone enter ordinary inference. Source manifest
3eac357f6681b57adc53a3dddad1356654033454f6ba057e5d16a4382f7a9b7e.
Owner approved12fixed representative checks/6recordings,0issues; not first12,
uniform random selection, whole-corpus or exact-boundary certification.
[Actual owner report](evidence/2026-10-16/musdb-owner-spotcheck-v1.json).
Do not ask again. Official50test payloads remain zipped/unopened; test word
references not downloaded. Artist splits fixed before labels; aliases remain risk.

Separate NUS-48E:48performances/20compositions/12singers. Original author sung
phones manually annotated/cross-checked; spoken automatic labels excluded.
36train/9singers,11accepteddev/3singers; compositions overlap, not final test.
Original times/sample clocks/hashes retained. Ambiguities masked; ADIZ-09
quarantined for consistent2.88s offset candidate without shifting labels.
Physical checks on48/four waveform plots are not new human phonetic certification.
[Provenance/source checks](evidence/2026-10-17/nus-human-phone-source-and-fit-v1.json).
Train music:708accepted4s no-singing backgrounds/58songs; dev146/16artist-disjoint
songs. Source-author gaps and strict original-vocal screen, no separator/teacher.

MulJam supervision quarantined/preserved. Four tiny exact English UltraStar
pairs and three owner-inspected community metal charts remain supplements or
exposed regression. No200song human corpus claimed ready. DALI v2owner request
pending; v1also restricted, no files/access bypass. GTSinger/PopBuTFy have
identified application/indemnity terms; no acceptance/application/payloads.
NHSS requires signed license, not acted on. [Source details](research/HUMAN_TIMED_SOURCES.md).

Training-only stem-energy diagnosis:41.16%of14372half-second active-vocal text
windows fall below-5dB relative to approximate mix-minus-vocal residual;12.64%
below-10dB. Current overlays stop at-5dB. Inspect harder accompaniment after the
fixed-label pilot; not a proven cause or a change to the initialization pair.
Residual energy/.015RMS screen is not human activity gold.
[Reproducible source/result](evidence/2026-10-17/training-mixture-balance-v2.json).

## Models and measured quality

All following jam01results are already exposed regression, availability-aware
CPU received240ms replay, with references read after logs freeze. No browser/
capture overhead or independent-test claim. Same display denominators/gates.
Numeric conditional graph masses are not calibrated or matched display precision.

| Frozen model/checkpoint | Correct coverage | All-display precision | Missed lines |
| --- | ---: | ---: | ---: |
| Older NUS weighted-forward v10 |53.10%|55.51%|13/42|
| Own character CTC10180 |0%|0%|42/42|
| Older speech Emformer char mean-loss800 |0.405%|19.06%|42/42|
| Own dense-phone clean selected1250 |3.491%|2.598%|40/42|
| Own dense phones +music selected3250 |6.939%|7.332%|38/42|
| Own dense phones +music terminal4000 |8.496%|8.956%|38/42|
| Own real-mixture phone CTC2000, dense output |5.941%|7.000%|38/42|
| Same model, actual sequence blank/head |0%|no display|42/42|
| Own anchored dense-path500 |4.843%|8.547%|40/42|
| Scratch full-encoder phone selected1900 |12.673%|19.322%|36/42|
| Scratch full-encoder phone terminal2000 |5.310%|11.737%|40/42|
| Pretrained full-encoder selected/terminal2000 |8.354%|11.148%|37/42|
| Own manual-phone CTC shared-head300 |0%|no display|42/42|

No useful highlighting model established. Architecture/data/objective comparisons
are declared, not pure initialization controls.
[Older five-song scores](evidence/2026-10-16/weighted-forward-all-display-v1.json),
[scratch full-encoder review](evidence/2026-10-17/full-encoder-phone-scratch-2000-review-v1.json).
Fixed selectivity diagnostics fail to rescue scratch: .95→.999reduces selected
precision19.32%→16.07%, coverage12.67%→2.97%. Older baseline at .99has68.84–93.05%
precision and36.59–59.47%coverage across five exposed songs. No deployment point
selected. [All fixed thresholds](evidence/2026-10-17/fixed-phone-selectivity-review-v1.json).

Primary own2.072M model: cached spectral CNN/3uniGRU with per-frame normalization;
all original learned acoustic weights fresh. Dense40outputs mean39sounds+human
silence0, not CTC blank. Original recomputed-window baseline retained.
Music overlays improve synthetic phone robustness, not natural highlighting.
Real-mixture canonical-phone CTC and one4xcoefficient control failed with sparse
blank collapse; no more coefficient/bias series. Latent dense-HMM path training
collapsed toward silence; activity anchoring improved that diagnostic but still
failed after500. Validation no_grad repair preserved exact model/AdamW/4RNG
state in an explicit source-specific fork. Original runs retained.
[CTC balance](evidence/2026-10-17/phone-CTC-balance-terminal-v1.json),
[path/actual-CTC review](evidence/2026-10-17/phone-path500-and-actual-CTC-review-v1.json).

Matched full-encoder control:63.648M in each arm, same fresh phone/activity heads,
native40ms grid,160ms main+40ms real right context+12.5ms spectral context, cached
attention, fixed shared speech normalization constants. Scratch loads no learned
encoder weights; comparison loads full cached official speech encoder.
Same NUS/manual native labels,4music profiles,LRs,2000updates. All logged
crops/profiles/LRs/dev support and final4sampling/noise/Torch RNG states match. Scratch1227.03s/
1.432GBpeakGPU; pretrained1306.78s/1.430GB. Terminal clean voiced-phone accuracy
48.81%/73.93%. Selected development-loss checkpoints1900/2000. One seed/shared
LRs are a bounded control, not convergence or independently tuned budgets.
Wall times include different local loads; received quality is a separate outcome.
[Full matched receipt](evidence/2026-10-17/full-encoder-phone-2000-pair-v1.json).
Full originals retained; inference-only exports preserve model tensors/contracts.
[Actual terminal/selected received review and exact exports](evidence/2026-10-17/full-encoder-phone-2000-received-review-v1.json).
The full pretrained arm still has58.95%voice-positive gap frames on jam01versus
71.15%scratch terminal; better clean phones do not establish mixture alignment.

Direct human-phone CTC: original NUS interval sequences, adjacent repeats retained,
unsafe sequence crops keep dense CE.243/288deterministic train and63/88dev crops
accepted; seven target/actual-gradient tests pass. CPU4example preflight2.716s,
finite norm6.44. Continues own overlay3250weights, fresh separate blank, no outside
acoustic teacher or MUSDB word/vocal labels. Not fresh initialization at this stage.
[Source/preflight](evidence/2026-10-17/nus-direct-human-phone-CTC-preflight-v1.json).
Shared300: phone PER77.37%→87.26%, dense voiced accuracy56.39%→54.75%, CTC loss
.440→.220. Emitted phones299→120against769references; deletions472→649. Emitted
peak correctness68.56%→82.50%on clean source frames, but real received highlight
0%/all42missed, recent-phone gate passes0events. Hold instead of extending from
loss alone. [Frozen source/received diagnosis](evidence/2026-10-17/nus-direct-human-phone-CTC-300-review-v1.json).
Single matched separate-sound-head control: initial own parent/blank outputs and
RNG match, all4preflight losses bit-equal, same data/loss/schedule. Additional
10,023own-initialized/copied parameters allow CTC and dense sound projections to
learn separately. Clip5unchanged; gradient geometry differs.23focused model/loss/
runtime/export checks pass. No trained benefit claimed.
[Control preflight](evidence/2026-10-17/nus-human-phone-separate-head-preflight-v1.json).
[Its matched300result](evidence/2026-10-17/nus-human-phone-head-sharing-300-v1.json):
PER88.30%vs87.26%shared,0received coverage; not a convergence-limit finding.

Direct onset supervision represents19155/19231training and5905/5927dev positive
source phones (99.60%/99.63%) at original20ms centers; masks ambiguous/short events,
does not shift source times. Train-only positive weight12.261. Own CNN/GRU plus
fresh512input onset head uses current hidden and its causal difference; no future.
300updates: clean onset AP.0396→.4889, positive rate.0611; fixed posterior.5
precision78.95%/recall5.58%. Dense voiced-phone56.39%→54.66%. No useful first-listen
result: initial and300categorical replays both0coverage/0precision/all42missed,
only reach line1. Model/clock/source-matched comparison frozen separately.
[Source/preflight](evidence/2026-10-17/nus-direct-onset-source-preflight-v1.json),
[actual categorical failure](evidence/2026-10-17/onset-categorical-300-review-v1.json).
23focused tests pass including dense/event stream chronology, long held
phone→silence, repeated event graph path enumeration, actual typed loader and
rejection of event0as dense silence. These establish contracts, not lyric quality.
CTC replay exposes previous-line trailing blanks as a separate policy, preserving
the original gap default. Blank means no label, not acoustic silence. Identical
CTC paths; unchanged voice/phone gates. Six runtime/replay tests pass; no learned
quality claim. Export descriptions retain the actual supervision provenance.
[Design](../experiments/streaming-pilot/PHONE_DESIGN.md).

## Integration, scaling and reset continuity

Opt-in extension/helper receives real packets; completed-recording cache stays
distinct. Controlled browser capture reached13actual model packets, all abstained.
Historical extension93pass/3opt-in skipped; fixture/lifecycle tests establish
plumbing, not Spotify catalog quality. Dense phones and native full-encoder phones
load through CPU helper with seek/pause/gap/old-track/expiry/no-cache tests.
[Helper usage](../experiments/streaming-pilot/STREAMING_HELPER.md).

Nested20/40/73additional real-mixture song pools prepared before outcomes:
20/40/50artists,405/833/1254text sections. Not trained, not200independent songs or
proof that collecting more helps. Fix useful supervision/model before blind scale.
Data-scaling fits, useful scratch/pretrained quality, untouched artist-held-out
evaluation and real Spotify highlighting remain unfinished.

Owner reset wake-up: native one-time heartbeat spotifixer-morning-resume ACTIVE
for **October17 09:01Toronto**, four minutes after revised08:57reset. Current chat
only; previous chat stays paused. Checks actual Goal/jobs/checkpoints, avoids
duplicates, honors22:00deadline and disables itself after handling. Needs laptop
awake/Codex running; cannot override account limits. Owner used reset; no agent
account changes. [Verified update](evidence/2026-10-17/morning-resume-automation-v2.json).
