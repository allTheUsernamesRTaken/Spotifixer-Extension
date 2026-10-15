# Overnight correctness review

This is the single coordinator's separate review pass, not an independent agent
review. It records defects and follow-up evidence rather than claiming accuracy.

## First pass, during the initial development sweep

- Inspected the received-packet path, tracker, worker/model arguments, availability
  arithmetic, evaluator denominators, checkpoint receipts, and replay rendering.
- Confirmed all ten full-mix fixtures have exactly matching plain-lyric and
  reference text/order; audit: `experiments/streaming-alignment/results/input-audit.json`.
- Confirmed a detached test process survived the launching shell. Windows venv
  launchers can have a different interpreter PID; batch manifests record the
  coordinator and child PIDs. Timeout termination uses only the owned child tree.
- Actual smoke replay was loaded in Chromium, checked for script errors/local
  audio, and visually inspected. Synthetic UI tests separately check availability,
  corrections, text rendering, failure navigation and keyboard seeking.

Changes to make before freezing the evaluation configuration:

1. Extend replay inspection beyond audio duration so a late prediction/correction
   in the inference drain remains inspectable. Playback must remain clamped to
   real audio while the inspection clock can continue.
2. Reject reference/lyric text or order mismatch in the evaluator. Existing data
   matches, but the custom-input reproduction path must not score wrong indices.
3. End a fatally failed run's coverage at its last completed event rather than
   carrying the last prediction through unprocessed audio. Keep that missing
   portion in the denominator. Display termination in replay too.
4. Automatically snapshot source at batch launch and reject source changes between
   songs. Imported evaluator code must agree with the recorded source hash.
5. Validate fixed queue IDs and input paths before launching workers.

Do not edit running pipeline source midway through this sweep. Preserve its
outputs/source snapshot, apply these fixes together, run regressions, and rerun
the development jobs under the final source hashes before selecting a window.
These are correctness/inspectability fixes, not acoustic or tracker tuning.

## Browser capture checks

The initial full suite had 29/31 passes; both concurrent real-audio cases failed.
Running the five capture checks alone with one worker passed. Startup waiting and
capture-error diagnostics were added, and the suite now uses one worker to avoid
host audio/browser contention. During an active GPU experiment, a full run passed
33/34 checks; the cutoff test saved the exact 30 seconds but took 37.641 seconds,
exceeding its 35-second wall-time requirement. Do not weaken that assertion.
Run the final suite after heavy GPU work has ended and report its actual outcome.

Final review, regression counts and resolved/remaining findings will be appended
after final-source experiment outputs exist.

## Corrections before final-source experiments

All five first-pass items were addressed together. Focused regressions increased
from 11 to 15 and pass; replay browser checks now cover inference drain and fatal
termination. The full suite passes 35 checks with one worker and an idle GPU.
The 35-second cutoff assertion was retained.

During the initial sweep there was an approximately two-hour execution gap.
One event's simulated availability exceeded 7000 seconds, and that run is excluded
from final measurements. Only the verified coordinator tree was stopped.
The final runner checks UTC between bounded child waits, rejects service over
120 seconds, and holds a process-scoped Windows idle-sleep inhibitor while each
batch runs. This inhibitor is released on exit and cannot prevent manual sleep,
shutdown or loss of power.

Final experiment source hash:
`e28025e3ccd9c9385b23437d0809a8d9d07bf198b134ffba8215b7f60f86e523`.
The source snapshot, final configs and per-song receipts permit verification.
Pipeline source remains frozen until the fixed evaluation finishes.

## Final review and verification

- Final pipeline completed all six development and eight evaluation jobs under
  the frozen source hash. Config selection occurred before evaluation inference;
  all evaluation jobs used 10-second windows and the original tracking settings.
- Read the final packet/model/reference interfaces, timing arithmetic, failure
  handling, hash receipts, source snapshots, process termination, selection guard
  and replay clock paths. No blocking correctness issue remained in this measured
  path. Quality failures are retained in the report rather than treated as passes.
- Current-source receipts validate for all 14 main jobs and the documented actual
  CSD reproduction. Independent 1 ms midpoint integration agrees on all main
  scores, with a maximum difference below 0.0031 sung seconds.
- All 15 Python regressions and 37 browser checks pass. Browser checks selected
  every one of the 14 full-mix replay entries, loaded local WAV metadata and
  exercised failure navigation. Both full-mix screenshots were visually inspected.
  Synthetic late-result/fatal-failure checks remain separate from model evidence.
- Python compilation, pip dependency check and Git whitespace check pass. Initial
  source backup comparison shows only expected edits to overnight state/log,
  local test configuration/capture diagnostics and the new recovery helper.
  Original extension and earlier experiment source are unchanged.
- Process audit found no remaining owned model/coordinator processes. GPU compute
  query was empty; no local service or scheduled continuation remains.
- Final pooled evaluation: 16.8646% coverage, 58.4985% sung abstention, 40.6362%
  accuracy when predicting, 64/358 stable acquisitions, 38 incorrect jumps,
  zero failed songs/inference exceptions. This fails the proposed quality targets.
  Repeated-position mistakes and a 54.837-second boundary outlier are inspectable.

The local service is deferred after this negative baseline result. The morning
report recommends an exact-recording offline-cache prototype and further acoustic/
cursor research before live integration. No training, paid resource, upload, push,
account change or subagent was used.
