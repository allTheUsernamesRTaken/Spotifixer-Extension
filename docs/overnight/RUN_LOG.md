# Overnight run log

## 2026-10-15: preparation only

- Saved the bounded execution plan, start prompt, continuation prompt, initial
  state, and morning report template.
- Inspected the existing experiment structure and current branch. Experiment
  source includes untracked files; a new worktree would not contain them by default.
- Verified that the experiment Python executable exists.
- Inspected CLI help: version 0.125.0, with noninteractive exec/resume commands.
  A login-status check failed on global config parsing. No config was changed.
- No new model experiments, detached jobs, Goal, scheduled continuation, paid
  resource, or overnight coordinator was launched.

Future entries should state the timestamp, milestone/job ID, files changed,
commands/evidence, result, failure if any, and the exact next action. Keep model
results in their own structured artifacts rather than copying large logs here.

## 2026-10-15: allowance-constrained plan refinement

- Recommended one GPT-6.1 Sol agent, High reasoning, Standard speed; no subagents.
  This is saved guidance, not an application/global configuration change.
- Prioritized a complete tested causal benchmark and replay before optional
  service work, with a separate final review/check stage.
- Assigned deterministic experiment batches to local scripts so already-defined
  compute can progress during an allowance gap without further agent calls.
- Recommended a fresh execution chat in the existing local checkout, then using
  that same execution chat for continuation. No new worktree is required.
- Updated quota guidance to distinguish active-turn fair-use continuation from
  subsequent turns and automatic restart. No runtime or schedule was launched.

## 2026-10-15T06:29:00.594086+00:00

- M0: verify cached weights/fixtures and existing tests; implement causal engine/evaluator, then run a CSD smoke test before the fixed development sweep.

## 2026-10-15T06:35:40.043170+00:00

- M0 complete: backup of 67 source files, 44.6 GiB free, cached base.en and CUDA verified. Next: run actual CSD audio through the complete prediction/evaluation/replay path; then launch the saved six-job development sweep after smoke checks.

## 2026-10-15T06:37:23.441324+00:00

- M1 smoke complete: 10 actual Whisper events on CSD, zero correct-line coverage (transcription errors and FIFO backlog); no inference exceptions. Eleven mechanics tests pass. Five capture tests pass serially; serialize that file to avoid host-audio contention. Detached probe completed after its initiating shell exited. Next: launch the fixed six-song/config development sweep with a bounded serial worker, then inspect replay and select one frozen configuration.

## 2026-10-15T06:40:22.375628+00:00

- Development batch verified alive with per-event/per-song writes and GPU activity. Eight additional English mixes prepared from a pinned dataset revision by deterministic name order, with hashes and duplicate checks; configuration will be frozen after the development sweep. Replay screenshot inspected; three new browser tests passed. Full-suite capture startup is still flaky under load, so test diagnostics now expose captureError and await action-listener readiness.

## 2026-10-15T08:38:07.836109+00:00

- Review found replay drain-time visibility, reference-text validation, and partial-failure accounting improvements. Preserve this initial development sweep and its source snapshot, then apply the fixes as one set and rerun hash-invalidated development jobs before freezing evaluation. Do not change acoustic/tracker settings. Run final capture checks after GPU work; under load, the cutoff saved 30 s but exceeded its 35 s wall-time assertion (33/34 full-suite checks passed).

## 2026-10-15T08:39:05.792884+00:00

- Initial sweep stopped via its verified owned process tree after an approximately two-hour execution gap contaminated inference timing (jam01-w20 available_at exceeded 7000 s). Preserve initial artifacts; apply review fixes and UTC watchdogs, then launch final-source development jobs in results/development-final. Original 14:27:36 UTC deadline is unchanged.

## 2026-10-15T08:42:47.464561+00:00

- Review fixes implemented and 15 focused regressions pass: evaluator text/order guard, conservative partial-failure coverage, replay inference-drain clock, validated queues, immutable source snapshots, UTC job watchdog and 120 s service budget. Added process-scoped idle-sleep inhibition for Windows batches after the execution gap. Next: complete idle-GPU browser checks, then run the final six development jobs and freeze a window before eight-song evaluation.

## 2026-10-15T08:43:49.752617+00:00

- Launching fixed final-source pipeline: six development jobs -> select maximum pooled coverage (ties: smaller window) -> freeze -> eight predetermined evaluation mixes -> summary and replay bundles. Fifteen Python regressions, 35 browser checks, compileall and pip check pass. No audio/tracker/model tuning after evaluation. Next: inspect pipeline/result manifests, validate hashes and outputs, finish report and final review.

## 2026-10-15T08:44:45.554299+00:00

- Final pipeline verified alive with temporary Windows idle-sleep inhibition and its saved source snapshot. Active stage: development. Keep core source frozen until development/evaluation complete; do independent documentation and inspect failures only. The final report will exclude the interrupted initial timing run.

## 2026-10-15T08:55:06.606520+00:00

- Final-source development continues without inference exceptions or source-hash changes. First four cases show poor coverage; the 30 s cases remain in the fixed comparison. Added a separate 1 ms numerical result auditor (not part of inference/scoring) to check final saved scores and current-source receipts. Next: verify frozen configuration/evaluation transition, inspect all failures and run final audit/checks.

## 2026-10-15T08:57:11.797897+00:00

- Final development complete: pooled correct-line coverage 5.6301% (10 s), 3.4886% (20 s), 0.4829% (30 s). Saved rule selected 10 s and froze at 08:56:11 UTC before evaluation started. Fixed eight-song evaluation is running; no post-evaluation tuning. Next: audit all outputs, inspect recording/failure replays, run final reproduction and checks, replace running morning report with final measurements.

## 2026-10-15T09:04:43.678034+00:00

- Five of eight fixed evaluation recordings complete; no inference exceptions observed in completed final-source jobs. Coverage varies strongly by recording and remains below the proposed target. Final numerical/browser audits and an exact reproduction run are ready; keep model/tracker/config frozen. After the batch exits, inspect every replay recording and save the measured negative-result handoff.

## 2026-10-15T09:08:36.883167+00:00

- All final-source experiments complete: six development jobs plus eight evaluation recordings. Frozen 10 s evaluation achieved 16.8646% correct-line coverage, 58.4985% sung abstention, 40.6362% accuracy when predicting; only 64/358 lines stably acquired. Both independent numerical audits pass (14 jobs); 15 Python regressions pass. Reproduction and full browser inspections are being finalized; next write final morning report and verify no owned workers remain.

## 2026-10-15T09:15:17.927947+00:00

- Completed required overnight outcome. Final report, compact measured evidence and inspectable development/evaluation replays are saved. All 14 main jobs, independent numerical audits, documented actual-model reproduction, 15 Python regressions and 37 browser checks passed. Baseline quality is negative (16.8646% coverage); optional service deferred. No owned workers, GPU model, service or scheduled continuation remains. Next decision: offline exact-recording alignment/cache prototype; do not present these results as production streaming quality.
