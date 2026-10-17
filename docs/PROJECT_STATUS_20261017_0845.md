# Spotifixer current work period

Updated2026-10-17T08:30Z. **Feature incomplete; native Goal ACTIVE, verified08:11Z.**
Owner explicitly continued after reporting a reset and revising its time08:57.
Earlier automatic continuation restored ACTIVE07:18Z after07:17usageLimited;
08:04still reported usageLimited, but the new owner continuation now reports
ACTIVE. No manual status override. Do not treat an earlier controller flag as
proof that a new authorized turn cannot work or end an active build for it.
Current local work: matched pretrained full-encoder fit, scratch quality review,
and a source-checked direct human-phone CTC pilot prepared for the next GPU slot.
Morning wake-up remains a fallback and inspects actual status before resuming. Previous chat
remains paused. Latest implementation/evidence checkpointe873796.
Start2d7b623; authority [AGENTS.md](../AGENTS.md).

- Deadline **October17 2026 22:00 Toronto = October18 02:00Z,1792288800**.
  Preserve a resumable checkpoint then; unfinished is not success.
- One agent/one heavy GPU job. Old storage caps removed;8.81GiB free at07:33Z.
  Laptop sufficient. No paid run, upload, push or rollout. Cloud needs approved
  maximum charge and total ceiling before its first paid run.
- Scratch is primary; pretrained comparison remains required, neither must win.
  Preserve code/audio/weights/receipts. [SOFA closure](PROJECT_STATUS_20261016_SOFA_CLOSED.md),
  [00:20 history](PROJECT_STATUS_20261017_0020.md),
  [02:02 history](PROJECT_STATUS_20261017_0202.md),
  [06:23 preserved checkpoint](PROJECT_STATUS_20261017_0623.md).
  [07:16 preserved checkpoint](PROJECT_STATUS_20261017_0716.md).
  Historical commands are not current authority.

Owner requested a reset wake-up while asleep. Native one-time thread heartbeat
`spotifixer-morning-resume` updated and verified ACTIVE for **October17 09:01Toronto**,
four minutes after the owner's revised08:57reset. Prior06:55schedule superseded,
original receipt retained. Current chat only, previous chat remains paused. It checks
actual jobs/Goal/checkpoints before resuming, avoids duplicate work, preserves
22:00deadline and disables itself after handling. Requires laptop awake/Codex
running for local execution; cannot override account limits. At07:08Z account
reported five-hour1%used/weekly92%used (historical, not current remaining usage).
Owner now reports consuming a reset; agent did not consume credits or make other
account changes. [Updated wake-up receipt](evidence/2026-10-17/morning-resume-automation-v2.json).

## Data and supervision

Human-author MUSDB sections: **74train songs/50artists,16dev songs/10artists**.
4.643h training music,2.480h transcribed vocal sections;1254text+635gap crops.
Coarse3–12s sections are not exact sung-line boundaries. Original studio-vocal
energy is an optional weak activity target; inference receives mixtures.
Owner approved12prepared checks across6recordings, zero issues. Fixed hashing/
representative sections, not first12 or uniform segments. [Scoped actual report](evidence/2026-10-16/musdb-owner-spotcheck-v1.json);
no invented per-field verdicts or whole-corpus certification. Do not ask again.

Corpus: experiments/streaming-pilot/results/musdb-corpus-v1, manifest SHA256
3eac357f6681b57adc53a3dddad1356654033454f6ba057e5d16a4382f7a9b7e.
Artist split fixed before labels; official test payloads stay zipped/unopened,
test word/lyric references not downloaded. Unknown artist aliases remain a risk.
MulJam200quarantined/preserved; inspected metal charts regression; tiny exact
UltraStar supplement kept. DALI access pending owner request, no files acquired.

Separate NUS-48E supplement: original author sung phones manually labeled and
cross-checked; spoken automatic annotations excluded.48performances/20compositions/
12singers,1.093GBoriginals+219MBPCM.9train/3dev singers fixed before payloads.
Original24bit stereo/16bit mono decoded explicitly; clocks verified. Original
times retained, ambiguous/unknown/zero-phone frames masked. Physical activity
checks onall48 plus4visually inspected plots found ADIZ-09 offset candidate2.88s
globally/in all thirds; quarantined without shifting timestamps. **36train and
11accepteddev recordings**, compositions overlap; not final test or human listening
certification. Research-only README/citation terms retained.
[Source/gradient/runtime receipt](evidence/2026-10-17/nus-human-phone-source-and-fit-v1.json),
[source provenance](research/HUMAN_TIMED_SOURCES.md).

Backgrounds: author no-singing MUSDB sections,300ms margins, strict quiet original
studio-vocal screen.717training candidates from58songs; relative residual cap
maxvocalRMS<=.02musicRMS leaves**708accepted**.149dev candidates from16songs leave
**146accepted**, artists disjoint. All source clips preserved. No separator,
ASR or teacher labels. Failed train-v1 Windows atomic-write attempt preserved
with external-stop.json; completed train-v2 retries transient metadata replacement.

## Models and actual first-listen evidence

Original windowed code/weights and raw-CNN attempts frozen. Raw scratch and narrow
CNN-kernel initialization controls failed; not convergence-limit findings.
Spectral character scratch2.069M reached10180updates; full speech Emformer63.64M
completed2000. Architecture/data/context/grid/objective differences are declared.

| Frozen jam01 received replay | Correct coverage | All-display precision | Unacquired lines |
| --- | ---: | ---: | ---: |
| Older NUS weighted-forward v10 |53.10%|55.51%|13/42|
| Own character CTC continued10180 |0%|0%|42/42|
| Speech Emformer, mean-loss800 |0.405%|19.06%|42/42|
| Speech Emformer, best-CER1900 |0.516%|4.48%|42/42|
| Own dense phones, mean-loss1250 |3.491%|2.598%|40/42|
| Own dense phones, terminal4000 |3.374%|2.356%|41/42|
| Own phones +music overlays, selected3250 |6.939%|7.332%|38/42|
| Own phones +music overlays, terminal4000 |8.496%|8.956%|38/42|
| Own phones +real-mixture CTC, early250 |4.257%|4.571%|40/42|
| Own phones +real-mixture CTC, early1000 |7.924%|9.244%|38/42|

Already exposed regression, not final test. References enter only after prediction
logs freeze. Native-vsPCM16 resampling differs by<=1LSB, declared. Different
architectures/data/checkpoints, not initialization-only comparisons or matched-
precision wins. All models fail useful highlighting. Gates/denominators unchanged.
[Older five-song rescore](evidence/2026-10-16/weighted-forward-all-display-v1.json),
[pretrained fit](evidence/2026-10-16/emformer-terminal-and-scratch-continuation-v1.json),
[phone terminal/paired launch](evidence/2026-10-17/phone-clean-terminal-overlay-launch-v1.json).

Fresh phone model: **2,071,593parameters**, fixed mel/energy +causal CNN/3uniGRU,
20ms frames/25ms window, bounded cached state. Human phone CE+.1activity BCE;
40outputs=39sounds+annotatedsilence, **not CTC blank**. All learned weights fresh.
Clean fit completed4000updates/1810.44s/69.26MBallocated GPU. Lastdev voiced-phone
accuracy54.70%; original mean-loss selector chooses1250 (54.68%), best observed
voiced accuracy56.43%at2750. Classification is not highlighting.
Studio-input character curriculum earlier showed no benefit; preserved, not repeated.

Dense-phone HMM uses supplied lyric pronunciations, optional silence, train-only
dwell/priors and CE-weight correction. Received-only periodic recovery; ambiguous
repeated lines abstain after seeking. No timing/duration oracle. Early750replay
9.90%coverage/7.02%precision and77.27s false gap display exposed music-as-singing.
Whole received clean dev samples retain56–57%raw phone accuracy; pure dev music
93.6%voice-positive frames. A unigram-null diagnostic is positive99.1%, no useful
gate sweep justified. [Design](../experiments/streaming-pilot/PHONE_DESIGN.md),
[early frozen evidence](evidence/2026-10-17/phone-hmm-and-background-plan-v1.json).

Final selected/terminal phone replays falsely display73.42/72.42s of89.37s gaps.
Terminal CPU replay packet latencyP95 .0754s, warm queue0, coldmax3.285s; concurrent GPU/CPU work,
no capture/transport, no isolated speedup claim. Fixed synthetic dev mixtures use
88crops+146dev backgrounds with exact input hash chains. Clean-selected1250
CE-corrected phone accuracy54.27%clean,29.04/20.71/14.60%at+5/0/-5dB profiles;
voice false positives on labeled silence2.33/72.18/81.44/90.13%. Offline acoustic
diagnosis only, not natural-song or first-listen success.

Paired750 checkpoints use bit-identical88dev inputs at every music profile.
Overlay training lowers false singing at0dB90.31%→11.91%, but sound accuracy
20.96%→18.88%. Jam01 correct coverage9.90%→2.66%, display precision7.02%→4.33%,
gap display77.27s→34.10s and abstention9.42%→60.73%; no useful quality gain.
Oracle supplied-phone phrases ononeclean dev performance give86.34%coverage/
97.53%precision with human frames,83.44%/84.99%with real received model sounds.
Ordinary author words on exposed musdb29 yield59.59%/94.18%coarse-section scores
from original studio vocals versus8.79%/7.23%from the mixture. Oracle phone
partitions/stems are unavailable product inputs; coarse sections are not exact
sung-line gold. These narrow diagnostics support mixture-domain failure, not a
universal tracker validation. RMS ranges overlap; no AGC/gain sweep justified.
[Frozen inputs/outputs and scoped findings](evidence/2026-10-17/phone-mixture-oracle-diagnosis-v1.json).

Paired overlay fit completed4000updates/1422.91s/69.26MB GPU; original clean-loss
selector chooses3250. Fixed input hashes match the clean control at every profile.
Corrected sound accuracy56.74%clean,46.23/38.55/29.46%at+5/0/-5dB; false singing
on manual silence1.44/10.96/19.87/29.67%. This is an acoustic robustness gain,
but selected/terminal jam01 still fail badly (table). Selected43.27s false gap
display, CPU P95 .0615s/warm queue0/coldmax2.194s; concurrent work, no capture or
isolated speedup claim. [Frozen terminal evidence](evidence/2026-10-17/phone-overlay-terminal-v1.json).

## Integration and checks

Opt-in experimental tabCapture→240msPCM→authenticated loopback→model/tracker→UI
path exists. Pause/seek/reset, old-response rejection and480ms expiry tested;
provider timestamps and completed-recording cache remain separate. Controlled
Chromium fixture had13actual model packets, all abstained; no Spotify catalog
accuracy claim. Synthetic nonempty envelope tests are separate.
Extension93passed/3opt-in skipped; explicit capture test passed historically.
Phone path now validates checkpoint/statistics snapshots and records pronunciations.
15model/session/HTTP/replay tests pass together;21acoustic/data/HMM tests passed,
plus updated background source-guard tests. Random-fixture lifecycle tests prove
plumbing, not learned quality. [Helper instructions](../experiments/streaming-pilot/STREAMING_HELPER.md),
[integration receipt](evidence/2026-10-16/live-stream-integration-v1.json).

## Owned jobs and next action

One heavy GPU job: **full-encoder pretrained continuation PID19208 /
launcher392**, output results/emformer-phone-pretrained-v1. Same original
2000step/eval100/stop2000/2400s cumulative budget, deadline1792288800.
The scratch arm completed2000/1227.03s/1.432GBpeakGPU. Its fixed development-loss
selector chooses1900. Thin selected/terminal exports and full originals preserved.
Received jam01 selected1900:12.67%coverage/19.32%precision,36/42missed;
terminal2000:5.31%/11.74%,40/42missed. Neither approaches the older baseline.
[Frozen scratch terminal review](evidence/2026-10-17/full-encoder-phone-scratch-2000-review-v1.json).
Fixed confidence-filter diagnostics also fail to rescue scratch: tightening graph
mass .95→.999 changes selected jam01precision19.32%→16.07%, coverage12.67%→2.97%.
The older baseline's same predefined family trades coverage for precision across
five exposed recordings; at .99, precision ranges68.84–93.05%and coverage36.59–59.47%.
No deployment threshold selected and numeric masses are not matched confidence.
[All fixed points, unchanged clocks/denominators](evidence/2026-10-17/fixed-phone-selectivity-review-v1.json).
Primary anchored dense-path v2completed500/789.45s/85.47MB and is checkpointed.
Its continuation command requires --resume-from v1/latest.pt alongside the same
original parent/data arguments; v2restores its latest state, never fresh100.
CPU native synthetic-overlay diagnosis: scratch exec70085 complete; pretrained
exec30416 complete. Received encoder100replays both complete and scored.
Check actual terminal status before starting the next GPU job. **Owned resumed
serial batch PID34628 / exec77291 / wrapper35132** resumes pretrained from284
after a safe5GiB-floor stop. Prior batch/checkpoint retained. Output
results/phone-encoder-pair-completion-v1/batch.json and pretrained-training.log.
Do not manually launch pretrained while this batch is alive. It stops for review
on a source failure, stop request, unmatched completion or deadline; child also
enforces cumulative2400s and5GiB floor. No scheduler/account action beyond the
separately authorized heartbeat, no quality promotion. This is a bounded two-arm
local batch, not another training framework. Current phase: training_pretrained;
latest verified600. Read-only resource monitor PID39224 / exec98908 records
free space/commit/checkpoint sizes in results/encoder-storage-monitor-v1.
FreeC7.477GB at08:29Z. Serialize large CPU model exports/evaluations with this
full-encoder GPU fit until the earlier transient storage drop is explained.
Historical detailed commands/
sequence-stage state remain in [07:33 archive](PROJECT_STATUS_20261017_0733.md).

Direct human-phone CTC pipeline is prepared, not yet GPU-trained. Original NUS
interval sequences retain repeated phones and source clocks; unsafe CTC crops
keep valid dense CE. Source checks accept243/288train and63/88dev crops. Seven
target/model-gradient checks pass, including silence-only empty transcripts.
CPU4example preflight:2.716s, finite gradient6.44. Continue original own scratch
overlay3250 weights, no outside teacher or MUSDB word/vocal labels. Next GPU slot:
train_nus_phone_ctc.py, steps2000/eval100/stop-after300/max-seconds1200/deadline
1792288800, original NUS/audit/708train-backgrounds and parent selected.pt from
results/phone-background-terminal-v1. Review before extending. No independence or
first-listen quality claim. [Source/preflight receipt](evidence/2026-10-17/nus-direct-human-phone-CTC-preflight-v1.json).
CTC replay now exposes a separate previous-line trailing-blank policy. Blank is
no emitted label, not silence; original gap policy stays default/frozen. CTC paths
are bit-exact between policies, unchanged voice/phone gates govern display. Six
CTC/replay tests pass, including sung tail→silence and reset/future contracts.
Not a measured quality improvement; the old collapsed head's failing phone gate
already prevents this policy from rescuing it. Test separately on the new pilot.
Training-only original-stem energy diagnosis: among14372half-second text windows
with original-vocal RMS>=.015,41.16%fall below-5dB and12.64%below-10dB relative to
mix-minus-vocal residual. Existing overlays stop at-5dB. This supports inspecting
harder accompaniment after the current fixed-label pilot, not a proven cause or
an augmentation change in the initialization pair. Residual energy/threshold are
approximate, not human activity labels. [Reproducible source hashes/results](evidence/2026-10-17/training-mixture-balance-v2.json).

The real-mixture CTC control and4xcoefficient continuation completed2000updates.
The4xarm worsened coverage/precision5.94/7.00%→5.28/5.94%, with more false gaps;
no further coefficient/blank-bias sweep. [Frozen comparison](evidence/2026-10-17/phone-CTC-balance-terminal-v1.json).
Resume contract repair and exact optimizer/RNG parity are archived, not undone.

Dense complete-phone HMM path training instead retains NUS frame anchors and
actual human-author MUSDB words. Canonical pronunciations/latent paths are not
manual phone times. Original100update run completed178.35s/85.47MB but collapsed
to dense silence: mean silence posterior.801 on sung jam01 frames; coverage1.02%,
96.57%sung abstention,41/42missed. Lower path loss alone was misleading.

A paired correction additionally supervises the summed39sound posterior using
the same weak original-studio-vocal activity target. No new words or phone times.
Both100update runs have identical final sample/noise/TorchCPU/GPU RNGs and parent.
The anchored run completed193.37s/85.47MB: clean-phone55.17%, sung silence.196,
gap silence.589. Received coverage4.18%/precision7.18%,49.43%sung abstention,
41/42missed,11.67s false gaps. It reduces collapse but still fails highlighting.
[Paired review and frozen evidence](evidence/2026-10-17/phone-path-anchor-100-review-v1.json).
Primary500received coverage4.843%,65.45%sung abstention,40/42missed. Clean dev
phone51.96%; validation loss1.5206 versus1.4400at100. Still fails; no automatic
extension or threshold sweep on lower training loss. Frozen500replay/emissions
at results/phone-jam01-path-anchor-500-v1, evaluation.json scored after freeze.
[Frozen500/CTC review](evidence/2026-10-17/phone-path500-and-actual-CTC-review-v1.json).

The earlier sequence model's actual learned CTC head has now been tested directly,
instead of only exporting its dense output. `replay_phone.py --sequence-output`
uses real sequence blank0+39sounds, standard repeated-phone CTC paths, identity
emissions and common received clocks/gates/recovery. Dense silence is never
renamed blank; dense retracking rejects this output. Five focused contracts pass,
including independent library CTC equality, internal blanks, seek ambiguity and
actual head/packet/future/reset behavior. Actual2000head gives0%jam01coverage,
100%abstention/42missed; mean blank.9283, only.61%frames have any sound>=.2 and
no accepted matched-phone evidence. No gating/blank-bias sweep. A spelling-only
source check finds55vocalization-only sections/406s,4.55%of text time; no new
label deletion/reweighting fit is justified by that fraction.

Resumed100→200hit a reproducible TorchScript validation failure: training-first
cached autodiff plans reject subsequent inference tensors. A strict v2fork
changes validation inference_mode→no_grad only; original100state and sources
remain untouched. Actual restored model/AdamW/all four RNG states/step/best are
bit-exact. Seven DP/anchor/repair tests pass and no_grad reproduction passes CPU
and GPU. It safely checkpointed157when storage briefly crossed the5GiB floor
during a large export, then resumed that157state. [Repair receipt](evidence/2026-10-17/phone-path-validation-repair-v1.json).
The previous failed PID4964 and storage-stopped PID4464 are gone; never relaunch
their original output as a fresh trial. Preserve external-stop.json.

The secondary full-encoder comparison now uses the same40dense phone targets and
cached Emformer architecture in both arms, differing only in learned encoder
initialization. All scratch acoustic weights are fresh; both arms share disclosed
fixed LibriSpeech normalization constants and identical fresh heads. Same original
human NUS intervals sampled directly at40ms centers, same crop/noise RNGs,
clean/+5/0/-5dB profiles, weightedCE+.1human activity,77accepted fixed dev crops.
Eleven end crops lack real right context and are excluded rather than padded.
This63.648M architecture differs from the2.072M primary CNN/GRU; do not confound
architecture and initialization. CPU paired contracts differ only in initialization
and its description; four examples match. Scratch100fit completed71.16s/1.428GB
peak GPU, clean voiced-phone19.84%. Pretrained100completed88.96s under concurrent
CPU replay, same1.428GB peak, clean voiced-phone27.67%. No runtime-speed comparison
under different CPU contention or convergence conclusion from100updates.
[Frozen same-state comparison](evidence/2026-10-17/full-encoder-phone-100-pair-v2.json):
all sample/noise/TorchCPU/GPU RNGs, logged crop/LRs and native dev support match;
contracts differ only in initialization and its description. Version2points to
frozen100metadata/replay checkpoints; v1kept as creation-time mutable-run record.
Actual received jam01 coverage scratch0%/pretrained1.373%,42/41missed; both fail.
Do not declare pretraining/scratch quality or convergence from this early check.
All four synthetic input chains match: raw clean/+5/0/-5dB phone accuracy
scratch19.84/13.62/10.98/9.30%, full-pretrained27.67/25.36/24.06/20.88%.
These offline primed native-grid metrics do not prove actual mixture highlighting.
[Early quality/noise review](evidence/2026-10-17/full-encoder-phone-100-review-v1.json).
CPU packet service P95 .180/.181s under differing concurrent load; after10received
seconds newest-acoustic-center age at availability P95 .284/.281s, cold readiness
4.44/4.94s. Age includes packet/context/compute and differs from line detection
delay. No browser/network/capture overhead or isolated speed claim.
[Clock-specific runtime receipt](evidence/2026-10-17/full-encoder-phone-runtime-100-v1.json).

Seven focused activity/model/data/replay tests pass across the latest runs:
anchor gradient semantics, direct interval masks, train/inference parity, packet
boundaries/future exclusion, reset state, equal heads/fixed constants, and actual
CPU encoder→HMM events/tail timing. Native replay snapshots sources/statistics/
checkpoint, uses same train-duration dwell policy at40ms and retains incomplete
encoder tail as scored abstention. Both arms keep original20ms training priors
and the50frame recovery minimum (2s at40ms); disclose when comparing architectures.

Next: freeze/score both encoder100received replays, verify paired crop/RNG/LR
state; continue promising pilots under bounded review. Finish actual quality
comparisons before claiming pretraining/scratch wins. Preserve all source/run
snapshots; never edit a live trainer's contracted dependencies. Laptop has about
8.8GiB free after initial encoder snapshots, keep5GiB floor before any larger fit.
No cloud, new dataset payloads or external uploads started.

Nested20/40/73training-recording pools are prepared before scaling fits, spanning
20/40/50artists and.794/1.631/2.480h text sections. Selection hashes artist/source
identity, independent of dev outcomes. Plan keeps original own overlay3250parent,
NUS36frame anchors/background sources/objective/tracker fixed and logs actual
sampled audio/compute. Counts are additional real-mixture supervision, not all
prior acoustic data. Two selection/leakage tests pass. **No scaling fit/result
yet**; results/phone-scaling-pools-v1.json is preparation only, not evidence that
more acquisition helps.

Checkpoint export now has an inference-only option:254.80MB instead of764.27MB
with optimizer moments. Actual100model tensors/contract/step are bit-exact.
Existing full originals and all100replay snapshots remain preserved. Future
exports memory-map frozen/stopped inputs and verify hashes before publication;
they must not read a running checkpoint. Use thin exports for later replays to
retain operating headroom. Current free space fluctuates; inspect before fitting.

Full-encoder dense phones now load through the opt-in CPU helper, with derived
native40ms duration-statistics snapshots/provenance and explicit silence checks.
Ten actual model/helper/session tests pass, including cached native encoder seek,
pause/resume, packet gaps, old sequence/track rejection, expiry and no cache.
Fixture weights establish loader/control behavior only; browser capture quality
is unchanged/unverified for this new branch. [Helper usage](../experiments/streaming-pilot/STREAMING_HELPER.md).
[Exact export/helper/pool preparation receipt](evidence/2026-10-17/full-encoder-phone-helper-and-scale-preparation-v1.json).

Data scaling, useful scratch/pretrained quality, untouched artist-held-out
evaluation and real Spotify highlighting remain unfinished. Test payloads stay
sealed; old listening servers/assets/exports remain preserved. Wake-up remains
ACTIVE for09:01Toronto and current chat only. Previous chat stays paused.
