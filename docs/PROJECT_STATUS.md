# Spotifixer current work period

Updated 2026-10-17T18:22Z. **Feature incomplete; native Goal ACTIVE, verified
17:51Z after owner continuation.** Previous chat stays paused. Start `2d7b623`;
latest committed implementation `00ebdf8`. Authority: [AGENTS.md](../AGENTS.md).

- Deadline **October17 2026 22:00 Toronto = October18 02:00Z,1792288800**.
  Preserve a resumable checkpoint then; unfinished is not success.
- One heavy GPU job. Owner authorizes bounded lower-cost
  routine delegation; Sol retains design, label/loss semantics and interpretation.
- Preserve all code/audio/weights/receipts. Large assets ignored. C free6.80GB
  at17:51Z; preserve5GiB operating headroom. No paid compute, uploads, pushes or
  rollout. Cloud needs concrete run/max-charge/total-ceiling approval first.
- The handled one-time `spotifixer-morning-resume` automation was deleted through
  the app. Do not recreate it or touch the previous chat.

History: [SOFA closure](PROJECT_STATUS_20261016_SOFA_CLOSED.md),
[10:56 checkpoint](PROJECT_STATUS_20261017_1056.md), which links earlier history.
Historical future commands are not current authority.

## Decision and owned work

The owner's anchoring concern is supported by repeated product failures. Recent
phone/onset/path variants do not justify another dwell/coefficient/confidence/
augmentation sweep. Finish the already trained20vs73counter, then close this
experiment family pending new evidence. Main uncertainty is useful received
audio/text discrimination in real mixtures, not a demonstrated state defect.
Scratch remains primary, not presumed superior. No useful highlighting model.

CPU driver exec29895 completed both five-song batches, output
`experiments/streaming-pilot/results/onset-scaling-five-regression-v1/{20,73}`.
Same five frozen exposed inputs and unchanged learned-onset HMM/runtime/display
gates; references entered scoring after predictions froze. Do not restart.
Both remain insufficient:20coverage5.1/9.9/3.8/60.9/17.2%,73coverage
3.3/18.5/7.2/55.7/15.0% in jam01/jam02/eval01/eval05/fresh08 order.
20fresh08 reaches83.4%precision at17.2%coverage; isolated high precision does
not repair broad misses. [Scaling review](evidence/2026-10-17/onset-scaling-five-received-v1.json).

**No owned training or inference job.** Contrastive exec88668, paired control
exec38690 and common-development probe exec19509 all completed their bounded
reviews. Both model runs are held at500, not complete2000schedules. Do not resume
them or build a decoder from their proxy gains. [Design and decisions](research/CONTRASTIVE_STREAMING_PILOT.md).

Fresh553442parameter causal spectral CNN/text model: original101.15s/114.9MB;
paired control42.10s/266.8MB,72eligible songs/8718possible pairs. Original query
AUC.512→.595did not establish audio matching. With common full-development lyric
candidates, original trained correct/wrong-audio top1both0%; paired3.125%/0%,
uniform chance6.32% (32sections/15songs; source dev split has10artists).
Paired fixed48pair query-audio accuracy50.23%, approximately chance. Training
also fails to show useful section retrieval. A two-section balanced sanity fit
75updates/loss.0285/100%preference confirms memorization capability only.
This new architecture/objective was investigated and rejected at its early
gate; no convergence/scaling claim. [Frozen comparison](evidence/2026-10-17/contrastive-pilot-review-v1.json).

Five tests cover arbitrary packets, future-prefix invariance, actual training
crop clocks, finite priming, query/negative semantics and balanced text-only loss
floor. CPU gradient preflight finite. Cached synthetic encoder RTF.0169in the
preflight/.0473in the training setup; excludes matching/tracker/browser/capture,
so neither is end-to-end deployment latency. All source/checkpoints preserved.

Next uncertainty: whether dense supervision from exact original studio vocals
can improve mixture acoustics while preserving original manual NUS phonetic
anchors. This uses original audio, not generated lyrics/teacher phone labels;
do not invent individual MUSDB phone times. Prepare a bounded source-vocal
reconstruction investigation before further weak-label collection/tracker work.
Architecture alone has not been identified as the failure cause. No paid compute.

Both training arms stopped100for review under the same2000update schedule,
same own onset1000parent, no outside acoustic weights:

| Development metric |20songs|73songs|
|---|---:|---:|
| Dense voiced-phone accuracy |53.74%|53.93%|
| Onset AP |.5666|.5643|
| Weak gap voice false rate |13.95%|18.70%|
| Dense silence on weak sung positives |30.39%|26.01%|

20fit388.96s/73fit194.26s under different local load, not causal speed evidence.
Both85.5MBpeak GPU.20ledger:200mixture draws/20songs/164distinct rows/72500frames;
73full ledger absent. Prepared pool metadata is immutable preparation state.
One100update/single-seed counter is not convergence or a scaling-law result.
20latest SHA80e41383962af3d76dcc8991d24294dbddd49a1d90cc181c5be0cc88e73bfdeb;
thin `onset-mixture-scale20-100-v1/inference.pt` retains identical model tensors.
73frozen at `onset-mixture-100-v1`; original resumable checkpoints retained.
New `review_onset_scaling.py` automates binding/exposure/scoring/six fixed
selectivity rows. Lower-cost agent owned only that routine script; supervisor
found/repaired a source-schema mismatch. Full report completed all guards.
`summarize_model_families.py` generates a35row/seven-family comparison, including
coverage at80/90%precision among six fixed filter points. These descriptive maxima
on exposed regressions are not chosen deployment thresholds or calibrated
confidence. [Generated comparison](evidence/2026-10-17/received-family-review-v1.md).

## Completed evidence and limits

Full63.648M encoder pair completed2000updates with matched data/schedule and
same dev selector; scratch selected1900/pretrained2000. Five received CPU scores:

| Exposed song |Scratch coverage/precision|Pretrained coverage/precision|Older NUS coverage/precision|
|---|---:|---:|---:|
|jam01|12.45%/18.92%|8.43%/11.19%|53.10%/55.51%|
|jam02|11.62%/18.50%|24.24%/33.26%|69.08%/65.99%|
|eval01|22.67%/39.46%|47.64%/62.91%|80.93%/68.04%|
|eval05|32.39%/41.95%|30.00%/56.29%|68.06%/59.26%|
|fresh08|1.54%/2.85%|26.55%/36.93%|73.10%/58.91%|

Pretraining helps several songs; neither arm establishes useful highlighting.
All six fixed selectivity points retained; no deployment threshold selected.
Older model/grid/PCM/startup differ, so no pure architecture/initialization claim
against it. RTF.248–.562, some cold-start queueing; actual availability retained,
browser/capture overhead excluded. [Frozen full review](evidence/2026-10-17/full-encoder-five-received-v1.json).
Original/harder onset1000five-song results are mixed, not an overall win;
both trail the older baseline. [Onset review](evidence/2026-10-17/onset-profile-five-received-v1.json).

State-horizon diagnosis completed:24fixed4s windows/three exposed dev singers/
3290voiced frames;8s priming vscontinuous state has zero voiced-class or voice
gate disagreements, max raw log-probability difference7.63e-6. No reason for a
state rewrite on these inputs, not certification for every mixture. Frozen
[Frozen state diagnosis](evidence/2026-10-17/onset-state-horizon-v1.json) and
source under experiments/streaming-pilot/results.
Earlier crossed oracle diagnostics identify acoustic degradation with music;
oracle phone queries/times never establish actual highlighting. All preserved.

## Data and product authority

MUSDB human-author sections:74train/50artists,16dev/10artists;4.643h mixtures/
2.480h text; canonical-phone eligible73train. Coarse sections are not phone/word
times. Original studio vocals supply weak activity/declared augmentation, never
ordinary inference. Owner12representative checks/sixrecordings found0issues,
not whole-corpus/exact-boundary certification; do not ask again. Official50test
payloads zipped/unopened, test word references not downloaded.

NUS original manual sung phones:36train/11accepteddev performances, disjoint
singers/composition overlap. ADIZ-09 quarantined2.88soffset candidate, no shifts.
Dense0is annotated silence, never CTC blank. Canonical phones from human words
are linguistic conversion, not manual times. Own continuation is not a fresh
initialization; no outside acoustic weights enter the scratch lineage.

CSD three source-only pairs completed:en011a108.75s,en013b45s,en015b68.57s.
39.22MBoriginal WAVs/24.73MBranged transfer; original44.1kHz stereo→16kHz mono,
clocks/hashes preserved. CSV/text matches/no large offset candidate on three
energy-triage plots. Not new human listening/whole-lyric certification. CSD
50English compositions/two keys/one singer are not100independent songs/artists.
Human note/syllable times and phone sequences are not phone intervals; energy
can precede notes. No CSDtraining/outside-note silence gold. Originals/prepared
labels/audio/plots/source retained at results/{csd-audit-sample-v1,csd-physical-audit-v1}.
Full English1.474GBnot acquired; re-estimate storage before larger acquisition.

MulJam unverified model labels quarantined. Small exact UltraStar pairs remain
supplements/regression. DALI access request pending, no bypass. GTSinger/
PopBuTFy/NHSS have unresolved acceptance gates, no acceptance. No200song human
corpus claimed ready. [Source provenance/terms](research/HUMAN_TIMED_SOURCES.md).

Controlled capture→prediction and opt-in extension plumbing verified;
highlighting quality is not. Received first-listen predictions, intentional
playback delay and completed-recording cache remain distinct. Test untouched.
