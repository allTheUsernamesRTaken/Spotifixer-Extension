# Spotifixer current work period

Updated 2026-10-17T18:39Z. **Feature incomplete; native Goal ACTIVE, verified 18:33Z after owner continuation.** The current
committed checkpoint is `cdaf69e`; this work period began from `2d7b623`. The previous chat stays paused. Authority:
[AGENTS.md](../AGENTS.md).

- Deadline: **October 17, 2026, 22:00 Toronto = October 18, 2026, 02:00Z (1792288800)**. Preserve a resumable checkpoint
  then; unfinished work is not success.

- Run one heavy GPU job at a time. The owner authorizes bounded, lower-cost routine delegation; Sol retains design, label and
  loss semantics, and interpretation.

- Preserve code, audio, weights, and receipts. Large assets stay ignored. Drive C: had 6.81 GB free at 18:27Z; preserve 5 GiB
  of operating headroom. No paid compute, uploads, pushes, or rollout. Cloud use needs approval of a concrete run plan,
  maximum charge, and total spending ceiling.

- The handled one-time `spotifixer-morning-resume` automation was deleted through the app. Do not recreate it or touch the
  previous chat.

History: [SOFA closure](PROJECT_STATUS_20261016_SOFA_CLOSED.md) and the [10:56 checkpoint](PROJECT_STATUS_20261017_1056.md),
which links earlier history. Historical future commands are not current authority.

## Current evidence and work

Recent phone, onset, and path variants do not justify another dwell, coefficient, confidence, or augmentation sweep. The
completed 20-versus-73-song counter and family review inform the next bounded step. The main uncertainty is useful
received-audio/text discrimination in real mixtures, not a demonstrated state defect. Scratch remains the primary path but is
not presumed superior. No useful highlighting model has been established.

CPU driver `exec29895` completed both five-song batches under the unchanged learned-onset HMM, runtime, and display gates.
They used the same five frozen, previously exposed inputs; references entered scoring after predictions froze. The results
remain insufficient. In `jam01`, `jam02`, `eval01`, `eval05`, `fresh08` order, coverage was 5.1%, 9.9%, 3.8%, 60.9%, and
17.2% for the 20-song model, and 3.3%, 18.5%, 7.2%, 55.7%, and 15.0% for the 73-song model. The 20-song model reached 83.4%
precision on `fresh08` at 17.2% coverage; that single point does not repair broad misses. See the [scaling
review](evidence/2026-10-17/onset-scaling-five-received-v1.json).

The contrastive original and paired pilots are held at 500 updates, not converged. Their common full-development probes and
family reviews are complete. Do not resume these 500-update contrastive runs
or build a decoder from their proxy gains. See [design and decisions](research/CONTRASTIVE_STREAMING_PILOT.md).

The fresh 553,442-parameter causal spectral CNN/text model used the original 101.15 s / 114.9 MB and paired-control 42.10 s /
266.8 MB setups, with 72 eligible songs and 8,718 possible pairs. Original query AUC improved from .512 to .595 but did not
establish audio matching. With common full-development lyric candidates, original trained correct-audio and wrong-audio top-1
were both 0%; paired results were 3.125% and 0%, against 6.32% uniform chance (32 sections, 15 songs; the source development
split has 10 artists). Paired fixed-48-pair query-audio accuracy was 50.23%, approximately chance. Training did not show
useful section retrieval. A two-section balanced sanity fit reached 100% preference after 75 updates at loss .0285; this
confirms memorization capability only. This architecture and objective were rejected at the early gate; there is no
convergence or scaling claim. See the [frozen comparison](evidence/2026-10-17/contrastive-pilot-review-v1.json).

Five tests cover arbitrary packets, future-prefix invariance, actual training crop clocks, finite priming, query/negative
semantics, and the balanced text-only loss floor. The CPU gradient preflight was finite. Cached synthetic encoder RTF was
.0169 in preflight and .0473 in the training setup; both exclude matching, tracker, browser, and capture work, so neither is
end-to-end deployment latency. All source and checkpoints are preserved.

### Original-vocal auxiliary investigation

The new original-studio-vocal auxiliary implementation is in `experiments/streaming-pilot/vocal_auxiliary.py` and
`experiments/streaming-pilot/train_vocal_auxiliary.py`. Three causal/source-clock tests pass. CPU four-example gradient
preflight `exec30084` completed with finite losses 2.0114, 2.3423, .84765, and .77984, gradient norm 3.8427, and 2.93 s
elapsed. The GPU fit PID27428 / exec13606 is terminal at500updates, output
`experiments/streaming-pilot/results/vocal-auxiliary-v1` (343.22seconds,
85.81MB peak allocated). **Held: do not continue. No owned heavy job is active.**
Clean/noisy voiced-phone accuracy changed55.17%/28.02%to54.03%/28.24%; no
reviewed checkpoint met both the1ppclean-retention and3ppnoisy-improvement
gates. Lower reconstruction loss did not yield useful acoustic improvement.
The reusable review script freezes the [failed gate](evidence/2026-10-17/vocal-auxiliary-review-v1.json).
See the [target, provenance, selection and stop plan](research/ORIGINAL_VOCAL_AUXILIARY_PILOT.md).

This is a training-only spectral head with 81 channels, attached to the own onset-1000 parent. Inference still receives
mixtures, and the manual NUS anchors remain. The auxiliary path is not a new fresh acoustic restart. Source spectral
reconstruction alone does not establish lyric highlighting. Do not treat it as individual MUSDB phone-time supervision or
generated lyric/teacher-phone labels.

Next data investigation: JamendoLyrics++ at commit
`13672014216f598ceba59f471159d2a379efc8d9` has80additional songs/64artist
strings and399.4MiB co-packaged MP3s. Paper provenance is model-seeded word
timestamps manually corrected/refined, with corrected words; not wholly manual
initial timing or bias-free labels. Only README/CSV/tree metadata have been read.
The lower-cost agent is resolving existing regression identities and metadata
overlaps; Sol will freeze artist splits before any new annotation payloads.
No new test payload is authorized for training. Per-track licensing is absent
from this repository; record public-source terms and any Jamendo track terms.

The two mixture pilots were stopped at step 100 for review under the same 2,000-update schedule and own onset-1000 parent,
with no external acoustic weights:

| Development metric | 20 songs | 73 songs |
|---|---:|---:|
| Dense voiced-phone accuracy | 53.74% | 53.93% |
| Onset AP | .5666 | .5643 |
| Weak-gap voice false rate | 13.95% | 18.70% |
| Dense silence on weak sung positives | 30.39% | 26.01% |

The 20-song fit took 388.96 s; the 73-song fit took 194.26 s under different local load, so this is not causal speed
evidence. Both used 85.5 MB peak GPU memory. The 20-song ledger records 200 mixture draws across 20 songs, 164 distinct rows,
and 72,500 frames. The full 73-song draw ledger is absent. Pool metadata remains an immutable preparation record. One
100-update, single-seed counter is not convergence or a scaling-law result.

The 20-song latest checkpoint SHA-256 is `80e41383962af3d76dcc8991d24294dbddd49a1d90cc181c5be0cc88e73bfdeb`. Thin
`onset-mixture-scale20-100-v1/inference.pt` retains identical model tensors. The 73-song inference artifact is frozen at
`onset-mixture-100-v1`; original resumable checkpoints are preserved. `review_onset_scaling.py` records binding, exposure,
scores, and six fixed selectivity rows. The lower-cost agent owned only that routine script; the supervisor found and
repaired its source-schema mismatch. The full report completed all guards.

`summarize_model_families.py` generates a 35-row, seven-family comparison, including coverage at 80% and 90% precision among
six fixed filter points. These descriptive maxima on exposed regressions are not selected deployment thresholds or calibrated
confidence. See the [generated comparison](evidence/2026-10-17/received-family-review-v1.md).

## Completed evidence and limits

The full 63.648M-parameter encoder pair completed 2,000 updates with matched data, schedule, and development selector.
Scratch selected step 1,900; pretrained selected step 2,000. Five received CPU scores:

| Exposed song | Scratch coverage / precision | Pretrained coverage / precision | Older NUS coverage / precision |
|---|---:|---:|---:|
| `jam01` | 12.45% / 18.92% | 8.43% / 11.19% | 53.10% / 55.51% |
| `jam02` | 11.62% / 18.50% | 24.24% / 33.26% | 69.08% / 65.99% |
| `eval01` | 22.67% / 39.46% | 47.64% / 62.91% | 80.93% / 68.04% |
| `eval05` | 32.39% / 41.95% | 30.00% / 56.29% | 68.06% / 59.26% |
| `fresh08` | 1.54% / 2.85% | 26.55% / 36.93% | 73.10% / 58.91% |

Pretraining helped several songs; neither arm establishes useful highlighting. All six fixed selectivity points are retained,
with no deployment threshold selected. The older model has different model, grid, PCM preparation, and startup, so no pure
architecture or initialization claim can be made against it. RTF was .248–.562, with some cold-start queueing; actual
availability is retained, while browser/capture overhead is excluded. See the [frozen full
review](evidence/2026-10-17/full-encoder-five-received-v1.json). Original and harder onset-1000 five-song results were mixed,
not an overall win; both trail the older baseline. See the [onset
review](evidence/2026-10-17/onset-profile-five-received-v1.json).

The state-horizon diagnosis used 24 fixed 4 s windows, three exposed development singers, and 3,290 voiced frames.
Eight-second priming versus continuous state had zero voiced-class or voice-gate disagreements and a maximum raw
log-probability difference of 7.63e-6. This does not justify a state rewrite on these inputs, but does not certify every
mixture. See the [frozen state diagnosis](evidence/2026-10-17/onset-state-horizon-v1.json) and source under
`experiments/streaming-pilot/results`.

Earlier crossed-oracle diagnostics identify acoustic degradation with music. Oracle phone queries and times are diagnostic
inputs; they do not establish actual highlighting. All evidence is preserved.

## Data and product authority

MUSDB has 74 training songs from 50 artists and 16 development songs from 10 artists; 4.643 h of mixtures and 2.480 h of
text; and 73 canonical-phone-eligible training songs. Human-author sections are coarse, not phone or word times. Original
studio vocals supply weak activity and declared augmentation targets, never ordinary inference. The owner's 12 representative
checks across six recordings found zero issues; this is not whole-corpus or exact-boundary certification. Do not ask again.
Official 50-song test payloads remain zipped and unopened; test word references were not downloaded.

NUS original manual sung phones cover 36 training and 11 accepted development performances, with disjoint singers and
overlapping compositions. ADIZ-09 remains quarantined as a 2.88 s offset candidate; no shifts were applied. Dense class 0
means annotated silence, never CTC blank. Canonical phones from human words are linguistic conversion, not manually timed
phones. Own continuation is not fresh initialization; no outside acoustic weights enter the scratch lineage.

Three CSD source-only pairs were completed: `en011a` 108.75 s, `en013b` 45 s, and `en015b` 68.57 s. Original WAVs were 39.22
MB; ranged transfer was 24.73 MB. Original 44.1 kHz stereo and converted 16 kHz mono clocks and hashes are preserved.
CSV/text matches and no large offset candidate were found on three energy-triage plots. This is not new human listening or
whole-lyric certification. CSD's 50 English compositions, two keys, and one singer are not 100 independent songs or artists.
Human note/syllable times and phone sequences are not phone intervals; energy may precede notes. No CSD training or
outside-note silence gold was used. Originals, prepared labels, audio, plots, and source are preserved at
`results/{csd-audit-sample-v1,csd-physical-audit-v1}`. The full English set (1.474 GB) was not acquired; re-estimate storage
before larger acquisition.

MulJam unverified model labels remain quarantined. Small exact UltraStar pairs are supplements and regression data. DALI
access request is pending; do not bypass it. GTSinger, PopBuTFy, and NHSS have unresolved acceptance gates and are not
accepted. No 200-song human corpus is claimed ready. See [source provenance and terms](research/HUMAN_TIMED_SOURCES.md).

Controlled capture-to-prediction and opt-in extension plumbing are verified; highlighting quality is not. Received
first-listen predictions, intentional playback delay, and completed-recording cache remain distinct. The final test partition
remains untouched.
