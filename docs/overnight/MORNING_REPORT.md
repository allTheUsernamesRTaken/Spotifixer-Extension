# Spotifixer morning handoff

**Completed the benchmark and replay; the baseline failed the proposed first-listen target.**
Frozen Whisper `base.en` plus lexical tracking achieved **16.86% correct-line
coverage** on eight additional recordings. This is a useful negative result for
this baseline, not evidence that all streaming alignment approaches are infeasible.

Run: October 15, 2026, **02:27:36 EDT → 05:13:52 EDT**. The original deadline
was **10:27:36 EDT** and was preserved across an execution interruption.
Final experiment pipeline: 04:43:50–05:06:54 EDT; final checks/report followed.

## What works

- One-second received PCM packets, rolling-window Whisper transcription, a lyric
  position tracker, explicit abstentions, and availability-timestamped corrections.
- A separate evaluator receives reference timing. Model worker arguments contain
  audio, plain lyrics, window, output and deadline; no reference timestamps.
- Atomic job/state files, flushed event logs, per-song checkpoints/hash receipts,
  source snapshots, an exclusive GPU lock, and bounded serial workers.
- Local replay pages show audio, predicted/reference positions, uncertainty,
  inference delay, failure cases and corrections arriving after the audio ends.
- One reproduction command runs actual inference, evaluates it, and generates a
  replay. No signed-in Spotify session is required.

## What was measured

The development sweep used the same **two full mixes / 114 lines / 459.112 s**
under three windows, with a two-second inference stride. The saved rule selected
maximum pooled coverage (ties: smaller window). **10 seconds was frozen at
04:56:11 EDT before evaluation inference.** No subsequent tracker/model tuning.

The fixed evaluation contains **eight different English full mixes, 358 lines,
1666.036 s of audio and 1022.086 annotated sung-interval seconds**. Selection was
the first eight dataset names in order, excluding development names, with exact
recording-hash duplicate checks. Nothing was selected by its score. These are a
small additional-recording evaluation; pretrained-data overlap is unknown.

| Split/config | Correct-line coverage | Sung abstention | Acquisition p50 / p95 (acquired lines) | Inference p50 / p95 | Peak allocated MiB |
| --- | ---: | ---: | --- | --- | ---: |
| Development, 10 s | 5.63% | 73.42% | 1.386 / 2.005 s (5/114) | 0.361 / 3.016 s | 490.1 |
| Development, 20 s | 3.49% | 65.76% | 1.707 / 3.368 s (3/114) | 0.740 / 3.307 s | 538.6 |
| Development, 30 s | 0.48% | 80.44% | not acquired (0/114) | 1.135 / 3.482 s | 589.1 |
| Fixed evaluation, 10 s | 16.86% | 58.50% | 2.062 / 4.537 s (64/358) | 0.408 / 3.422 s | 490.1 |

**Acquisition quantiles include acquired lines only.** Evaluation acquired just
**64/358** lines; **294** were unacquired. All missed intervals remain in coverage.
The proposed targets were 85% coverage and p95 acquisition under two seconds;
this baseline meets neither on the evaluation set.

Additional evaluation measurements:

- Correct sung time: **172.371 / 1022.086 s**. Accuracy conditioned on predicting:
  **40.64%**. Event abstentions: **565/837**; this differs from sung-time abstention.
- Event availability delay, including FIFO backlog: **0.455 / 7.543 s p50/p95**,
  maximum **27.112 s**. Queue p95: **5.543 s**. Real-time factor: **0.3405**.
  Average compute below real time did not prevent large outliers and stale output.
- **38 incorrect jumps**, **57 boundary revisions**, **zero inference exceptions**,
  **zero failed songs**. Prediction occupied **18.19%** of unannotated time; some
  of that may be unannotated vocals rather than hallucinations.
- First-emitted boundary errors: median **0.454 s**, p95 **1.903 s**, maximum
  **54.837 s**, on **156/358 lines** that received a boundary. Final revised errors
  were **0.451 / 2.015 s** p50/p95 and are retrospective; they never improve
  earlier coverage. Boundary emission coverage was **43.58%**.
- GPU peak allocated/reserved memory: **490.1 / 610.0 MiB**. These are PyTorch
  peaks after warmup, not total device-memory usage.
- Fresh-process model load: **0.834 / 0.911 s** p50/p95. Zero-audio warmup:
  **2.749 / 3.129 s**. OS caches were uncontrolled; this is not a cold-disk study.

| Evaluation recording | Coverage | Sung abstention | Acquired lines | First nonabstaining prediction |
| --- | ---: | ---: | ---: | ---: |
| Colour Out — Falling Star | 3.47% | 80.90% | 1/37 | 25.94 s |
| Cortez — Feel (Stripped) | 39.63% | 29.53% | 26/42 | 28.33 s |
| Explosive ear candy — Like The Sun | 7.42% | 73.71% | 3/46 | 24.00 s |
| HILA — Give Me The Same | 14.37% | 70.66% | 8/58 | 46.51 s |
| Jason Miller — Crowdpleaser | 4.33% | 42.05% | 0/82 | 31.37 s |
| KINEMATIC — Peyote | 31.40% | 47.72% | 10/14 | 26.34 s |
| LUNABLIND — Vision | 8.68% | 71.15% | 7/53 | 47.91 s |
| Lower Loveday — Is It Right? | 22.34% | 59.29% | 9/26 | 36.23 s |

First-prediction times are seconds from recording start, include introductions,
and do not imply that the first prediction was correct.

Hardware/software: **NVIDIA GeForce RTX 4070 Laptop GPU, 8188 MiB**, driver
592.82, Python 3.11.9, PyTorch 2.8.0+cu128, openai-whisper 20250625.
The local cached `base.en.pt` hash matches the existing model inventory:
`25a8566e1d0c1e2231d1c762132cd20e0f96a85d16145c3a00adf5d1ac670ead`.

Timing and scoring: packets are independently resampled after receipt, so no
future packet enters preprocessing. This introduces packet-edge padding compared
with a continuous resampler. Exact sung-interval integration uses the prediction
available at each moment; initial silence/abstention and failures earn no credit.
Stable acquisition requires one continuous correct second within the interval
(its full length for shorter intervals). Overlapping annotations each count.
The simulated FIFO clock is `max(prefix_end, previous_available) + measured_service`.
CUDA timing is synchronized. Model load/warmup occur before the simulated stream;
file writes, window-copy overhead, capture/network/browser latency are excluded.
These are single-pass **causal replay measurements**, not live Spotify latency.

## Reproduce and inspect

PowerShell, using the existing virtualenv and ignored local inputs:

```powershell
Set-Location 'C:\Users\danie\OneDrive\Desktop\Spotifixer-Extension'
& experiments/lyrics-alignment/.venv/Scripts/python.exe experiments/streaming-alignment/reproduce.py
Start-Process experiments/streaming-alignment/results/reproduction/replay.html
```

The reproduction command was actually run on CSD `en017a` (19.048 s, four lines,
20 s window): ten events, no exceptions, 3.30% coverage, zero stable acquisitions.
It is a path smoke check, separate from the full-mix evaluation. Reusing matching
outputs returns the saved timing observation; rerunning inference can vary timing.

Inspect the full-mix replays:

```powershell
Start-Process experiments/streaming-alignment/results/evaluation/replay.html
Start-Process experiments/streaming-alignment/results/development-final/replay.html
```

Both pages were loaded in Chromium and visually inspected. Every recording/config
was selected and its failure navigation exercised. Use the dropdown and inspection
slider; the slider extends beyond audio duration to show delayed inference drain.

To resume/reproduce the saved matrix, first inspect `results/pipeline.json` and
confirm no owned coordinator is active, then run:

```powershell
& experiments/lyrics-alignment/.venv/Scripts/python.exe experiments/streaming-alignment/overnight_batch.py --deadline 2026-10-15T14:27:36+00:00
```

The fixed deadline cannot be extended by a continuation. Completed songs are
reused only when input/config/code/weight and artifact hashes match. After the
deadline, only valid cached jobs can be reused; no new heavy work starts.
For custom PCM16 WAV data use `reproduce.py --audio ... --lyrics ... --references
... --window 10 --output ...`. Only the evaluator receives references.

Evidence:

- `experiments/streaming-alignment/benchmark_summary.json`: pooled results and frozen choice.
- `experiments/streaming-alignment/benchmark_per_song.json`: compact per-job results/hashes.
- `experiments/streaming-alignment/configs/frozen.json`: selection rule, source/config hashes.
- `experiments/streaming-alignment/configs/evaluation-selection.json`: names, licenses, URLs and hashes.
- `experiments/streaming-alignment/results/{development-final,evaluation}/`: manifests,
  raw events, run metadata, evaluations, receipts, verification and browser audits,
  WAV copies, replay pages and screenshots.
- `experiments/streaming-alignment/README.md`: detailed metric/recovery contract.

The dataset is [JamendoLyrics](https://huggingface.co/datasets/jamendolyrics/jamendolyrics),
pinned to `de188c963fd4539bc769b3feb83582e5a9595e36`. Per-song Creative Commons
attribution is retained locally. CSD is by Choi et al. (2020), KAIST, CC BY-NC-SA 4.0.

## Verification

- **15/15 Python regressions passed**: future-audio isolation, bounded windows,
  reference interface/text order, repeated positions, availability/revisions,
  partial-failure accounting, hash reuse, locks and owned UTC worker termination.
- **37/37 Playwright checks passed** after GPU work, including the original
  extension checks, actual controlled tab capture, CSD replay, and all 14 full-mix
  replay entries/failure navigation. Synthetic fixtures test mechanics only.
- An independent **1 ms midpoint-sampling audit passed all 14 final jobs**;
  disagreement was below **0.0031 sung seconds**. Current-source receipts passed.
- The documented actual-model reproduction passed; Python compilation, `pip check`
  and `git diff --check` passed. Final source hashes match the measured runs.

Re-run focused checks:

```powershell
& experiments/lyrics-alignment/.venv/Scripts/python.exe -m unittest discover -s experiments/streaming-alignment -p test_streaming.py -v
& experiments/lyrics-alignment/.venv/Scripts/python.exe experiments/streaming-alignment/verify_results.py --batch experiments/streaming-alignment/results/development-final
& experiments/lyrics-alignment/.venv/Scripts/python.exe experiments/streaming-alignment/verify_results.py --batch experiments/streaming-alignment/results/evaluation
npm test
```

No signed-in Spotify inference integration was tested. Controlled fixture capture
and earlier offline alignment results are not streaming model quality scores.

## Changes and remaining processes

- New benchmark/runner/evaluator/replay and compact evidence:
  `experiments/streaming-alignment/`.
- Overnight state/log, review and report: `docs/overnight/`.
- Replay tests: `tests/alignment-replay.spec.js`; capture startup/error diagnostics:
  `tests/streaming.spec.js`; one-worker test setting: `playwright.config.js`.
- Original extension source and earlier experiment source remain unchanged.
  Initial 67-file source backup: `results/backups/initial/manifest.json` in the new lab.
  All work stays on `experiment/lyrics-alignment`, uncommitted for inspection.
- **No owned inference workers/coordinators or services remain.** GPU compute-process
  query was empty. Process audit: `results/process-audit.json`. Batch manifests
  retain former PIDs and the fixed deadline; no continuation was scheduled.
- New download: **38.79 MiB**; combined new inputs/results approximately **0.44 GiB**;
  about **44.0 GiB** free. Within the saved download/output limits.

Final pipeline source hash:
`e28025e3ccd9c9385b23437d0809a8d9d07bf198b134ffba8215b7f60f86e523`.
Sources are snapshotted under `results/source-snapshots/`. No training, paid APIs,
rentals, uploads, pushes, account/billing changes or subagents were used.

## What failed or remains uncertain

- An initial sweep suffered an approximately two-hour execution gap: one measured
  service interval was **6824.127 s**. The entire initial sweep is preserved under
  `results/development/` and excluded from final-source measurements. UTC watchdogs,
  a 120 s service budget and temporary process-scoped idle-sleep inhibition were
  added. No persistent power setting changed; manual sleep/shutdown remains possible.
- Initial concurrent browser capture checks failed; a loaded-GPU run also exceeded
  the strict cutoff wall-time assertion. The suite now uses one worker; final idle-GPU
  run passed without weakening the cutoff assertion.
- Optional Whisper Triton median/DTW kernels could not launch; installed fallbacks
  ran successfully. No toolkit/dependency upgrade was attempted.
- This tracker still fails on singing, short lines and repeated passages. A two-second
  stride can miss short intervals; increasing frequency would also increase compute.
  No calibrated confidence probabilities were produced.

Concrete failures to inspect (displayed line numbers are one-based):

1. **Embers, 42.43 s:** prediction line 4 while reference line 3 is active;
   this case has 0.88% coverage and only 1/42 stable acquisitions.
2. **Is It Right, 124.31 s:** prediction line 16 while identical lyric text belongs
   to line 18. Text equality does not establish the correct repeated position.
3. **Falling Star, 182.55 s:** a boundary for line 25 estimates 174.90 s, while
   its reference onset is 120.063 s — a **54.837 s error**, issued much later.
   The evaluator never credits it as if available at its estimated boundary.

The optional local inference service was deferred after the negative quality
result. First-listen production use is not supported by these measurements.

## Next three decisions

1. **Use offline alignment plus validated exact-recording timestamp caching as
   the next delivery prototype.** Earlier offline evidence is in
   `experiments/lyrics-alignment/SINGING_MODEL_RESULTS.md`; validate version/offset
   and cache identity rather than treating those offline scores as streaming scores.
2. **If first-listen research continues, separate singing recognition from cursor
   tracking failures.** Compare another installed acoustic baseline and improve
   repeated-position handling on development data, then use fresh evaluation data.
   This evaluation has now been inspected and must not be called untouched again.
3. **Gate service/Spotify integration on improved measured coverage.** A later
   loopback service needs queue/reset/cancellation tests and a manual extension
   reload/capture pass. No user-only action is required to inspect tonight's artifacts.

## Resume evidence

Implemented/measured: resumable causal replay/evaluation, 14 final full-mix
experiment jobs on ten distinct recordings, 1530 saved prediction events,
15 focused regressions and 37 browser checks. Actual quality is the negative
result above. Training, a live inference service and deployment remain future work.
