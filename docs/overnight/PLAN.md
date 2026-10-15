# Historical first-night plan (superseded)

This is the completed first benchmark's historical specification. For active
feature work use the root [AGENTS.md](../../AGENTS.md),
[PROJECT_STATUS.md](../PROJECT_STATUS.md), and [START_PROMPT.md](START_PROMPT.md).
Its benchmark-only scope, training/integration deferrals, stopping rule and old
deadline do not apply to a newly authorized broad feature run. Preserve the rest
of this file as context for the original results, not an execution checklist.

Prepared October 15, 2026. This is an execution plan, not evidence that the
streaming model or service has been implemented. Nothing is scheduled or running
merely because these files exist.

## Outcome for the first night

Produce a reproducible answer to: can a baseline follow supplied English lyrics
using only music audio received so far, with useful accuracy and delay?

Required deliverables, in priority order:

1. A resumable causal replay runner and independent evaluator.
2. Actual model predictions, timings, failures, and an honest results report.
3. A local replay page showing predicted versus reference lyric positions.
4. If the first three are complete, a small local streaming-service prototype
   exercised with the controlled browser player. Personal Spotify UI integration
   is a next-day handoff if browser permission or extension reload is needed.

The minimum complete deliverable is one command that takes audio plus plain
lyrics, produces causal line-position predictions, evaluates them, and opens or
generates an inspectable replay. Prefer finishing this whole path over starting
several features. Service work must not consume the time needed to verify it.

## Model and allowance policy

Use **GPT-6.1 Sol, High reasoning, Standard speed** when available in the desktop
model picker. This is a workload recommendation, not a measured guarantee that
it maximizes completed work per allowance. Sol balances complex coding capability
and usage; High is chosen for causal evaluation and asynchronous-state correctness.
Do not use Max, Ultra, Fast, or Ultrafast as the unattended default.

One Sol agent does implementation, shell execution, experiment orchestration,
review, and reporting. Do not spawn subagents or silently switch models. A batch
script is not a subagent: it runs the fixed local experiment queue without model
calls per song. Subagents are not extra subscription allowance and can add model
calls/context overhead. A fresh reviewer can be requested by the user later.

Start a fresh local project chat with the saved prompt so it does not need to
carry the entire planning conversation. Keep the same checkout and use that new
execution chat for the post-reset continuation. Do not open a new worktree that
omits the existing untracked code or ignored inputs.

Treat the two available usage windows as priorities, not ten guaranteed hours of
continuous reasoning:

1. First allowance: build and smoke-test the complete small benchmark path; launch
   the bounded actual-model batch once it is trustworthy. Do not spend the whole
   window on architecture, tools, or further planning.
2. Allowance gap: an independently verified local batch can finish its fixed work,
   saving each song. No repeated agent calls are needed to poll it.
3. After reset: inspect actual outputs, fix the highest-value defect, finish the
   replay, run required checks and a separate final review pass, and write the
   morning handoff. Only then consider the optional service.

Use concise progress messages and targeted file/log reads. Avoid repeatedly
printing model outputs, full transcripts, or the complete repository into chat.
These measures reduce avoidable context; they do not replace correctness checks.

Use small modules, an explicit packet/prediction contract, and focused tests.
Reserve the final work stage for reading the changed code, checking failure paths,
running the meaningful checks, and documenting reproducible commands. Cut optional
scope before cutting causality checks, failure accounting, recovery, or review.

Do not make success depend on reaching an unproven accuracy target. Finishing a
trustworthy negative feasibility result is useful. Do not describe synthetic,
mocked, offline full-track, or reference-assisted results as live alignment.

## Existing starting point

- Workspace: `C:\Users\danie\OneDrive\Desktop\Spotifixer-Extension`.
- Current branch when planned: `experiment/lyrics-alignment`; verify on start.
- There are existing modified and untracked files. Most experiment source is
  untracked. Do not reset, clean, stash, overwrite, or broadly stage this work.
- `experiments/lyrics-alignment/` contains installed models, datasets, runners,
  and offline results. Its Python is `.venv/Scripts/python.exe`.
- Read `SINGING_MODEL_RESULTS.md` and `MODEL_COMPARISON.md` for model details.
  AutoLyrixAlign is an offline accuracy reference. Whisper `base.en` is a
  candidate baseline, not a demonstrated streaming winner.
- `experiments/streaming-input/` captures mono 16 kHz PCM in one-second packets,
  records playback snapshots, and tests exact packet replay.
- Two actual Spotify captures completed successfully. This proves the tested
  input path, not ML alignment quality or timing precision across machines.
- `tests/streaming.spec.js` has five streaming tests, including automatic cutoff.
  Recheck test counts rather than copying an old count into the morning report.

## Operating limits

- Initial run budget: at most eight elapsed hours from the initial launch.
  Record a fixed absolute deadline in `STATE.json`; a reset does not extend it.
  A user-provided earlier morning deadline takes precedence.
- Use local compute and existing weights first. No paid API calls, credits,
  rentals, subscription changes, public deployment, pushes, or external uploads.
- One agent writes source, and at most one heavy GPU job runs at a time. Do not
  launch parallel agents by default. Check existing processes before resuming.
- At most 5 GiB of new downloads and 15 GiB of new experiment outputs. Check
  available disk space first. Keep data, audio, models, and large raw logs ignored.
- No model training on the first night. No architecture rewrite, dependency
  upgrade sweep, WebGPU port, or infrastructure added only for resume keywords.
- Preserve the original lyrics extension. Extend the experimental input lab only
  after the benchmark works; keep any inference service bound to loopback.
- If a dependency fails twice by the same mechanism, record the evidence and
  choose an available baseline or finish the unaffected deliverables.
- Start no new heavy job in the last 30 minutes. Allow the active job to finish
  within the deadline or terminate only the verified process tree owned by this
  run, saving available per-song output. Never kill unrelated Python processes.

## M0: Preflight and durable recovery

1. Read this file, `STATE.json`, and `RUN_LOG.md`; inspect Git status and existing
   job manifests. Write a source-only backup of files about to be modified to an
   ignored output directory, with a file/hash manifest. Include untracked source.
2. Use this checkout with one writer. A new worktree will not automatically have
   the untracked experiment code, ignored datasets, models, or virtualenv.
3. Verify the existing Python environment, GPU visibility, cached `base.en`
   checkpoint, fixture files, and the relevant baseline checks.
4. Before substantive implementation, establish atomic state writes, a saved job
   manifest, per-song outputs, and an append-only experiment log. Record intent
   before launching a long job; checkpoint at every milestone and approximately
   every ten minutes while actively changing code.
   Keep this minimal: standard-library JSON/job files and subprocesses are enough.
   Do not build an orchestration framework, database-backed job system, or new
   scheduler. Reuse existing utilities when they meet the required behavior.
5. A job manifest records an ID, command, working directory, PID, start time,
   deadline, config/input/code hashes, stdout/stderr paths, and completion state.
   Never put credentials in job logs or manifests.
6. Prefer a bounded batch script that runs a fixed experiment matrix without
   asking the coding model to dispatch every song. It must flush each completed
   song and skip valid completed outputs on resume. Incomplete output is not a
   successful result. Use a process lock so two launches cannot run the same job.
7. If a batch is detached to survive a chat interruption, first verify that a
   short test process survives the initiating command. On Windows launch hidden.
   The process can continue computation while the agent has no allowance; it
   cannot autonomously implement fixes without the agent. Do not assume a tool
   subprocess survives application shutdown, sleep, or machine restart.

## M1: Causal replay and honest evaluation

Put the implementation under `experiments/streaming-alignment/`.

- Simulate incoming audio at one-second increments. Supply plain lyrics in
  performance order; never supply line/word reference times to the model,
  decoder, cursor selection, warmup, or model configuration.
- Keep reference files exclusively in the evaluator. A full-track alignment can
  be an explicitly labeled offline comparator; never use it to select a live
  text window or initialize the lyric cursor.
- Begin with the two existing Jamendo mixes for development and CSD only for a
  smoke check. These recordings have already influenced model choices; they are
  not a new held-out test set.
- Start with the installed Whisper `base.en`. A practical baseline transcribes
  an available rolling audio window, then matches observed words against the
  supplied lyrics with an explicit position tracker. Blindly forcing all future
  lyrics into an unfinished audio prefix is not a valid solution.
- Record silence, uncertainty, and failures explicitly. Repeated lyric lines
  require a tracked line index, not matching text alone. Do not fabricate a
  confidence probability from an uncalibrated model score.
- Each prediction event records stream/session ID, audio prefix endpoint, window
  bounds, sequence, predicted lyric index or abstention, inferred boundaries if
  any, monotonic inference duration, completion/availability time, and revisions.
- The evaluator separately measures correct-line coverage during annotated sung
  intervals, abstention rate, stable-line acquisition delay, incorrect jumps,
  boundary error where emitted, p50/p95 inference duration, end-to-end delay
  including simulated queue backlog, real-time factor, and peak GPU memory.
- Count all songs and sung intervals, including errors and abstentions. Show
  accuracy conditioned on predictions alongside total coverage. A timestamp
  revised after hearing more audio must not be scored as if known earlier.
- Measure first-prediction time and warm/cold model loading separately. Synchronize
  CUDA timing when needed; report the hardware and timing boundaries.
- Add meaningful regressions for future-audio isolation, reference separation,
  repeated lyric positions, and revision/availability accounting. A stub can
  test evaluator mechanics; it cannot establish model feasibility.

## M2: Bounded experiments and a decision

Run a small, fixed initial sweep: available-window sizes of 10, 20, and 30
seconds with a two-second inference stride. Save configs before running. Reduce
the matrix if the smoke test shows excessive runtime; do not launch a huge sweep.

Choose one configuration on the development recordings, then freeze it. If time
and download limits permit, evaluate 8-12 additional annotated English full-mix
recordings with deterministic selection, provenance, hashes, and no duplicate
recordings across development and evaluation. Do not choose evaluation songs by
how well the model performs. Describe unknown pretrained-data overlap honestly.
Do not tune again on that evaluation set and still call it untouched.

Example product targets for discussion are 85% correct-line coverage and p95
stable-line acquisition delay under two seconds on ordinary studio recordings.
These are proposed targets, not established performance or conditions that
justify endless retries. Report the full accuracy/delay/coverage tradeoff even
when no candidate reaches them. Keep the evaluation definition fixed.

Classify the next step using observed evidence:

- Good acoustics, bad line tracking: improve the cursor/decoder.
- Transcription failures on singing: compare another installed acoustic baseline
  or plan a singing-domain fine-tuning dataset.
- Useful tracking, high compute: profile repeated work and inference scheduling.
- Unacceptable first-listen quality: recommend offline alignment plus validated
  exact-recording timestamp caching as the deliverable fallback.

## M3: Inspectable local replay

Generate a local page or standalone HTML report with a playback cursor, predicted
line, reference line, delay, and uncertainty. It must display when a prediction
became available, including delayed corrections. Include several failure cases,
not just the best clip. Keep full audio local and ignored.

Give exact commands and paths so the user can reproduce the report in the
morning. Inspect the page with Playwright or a screenshot. Do not require the
user's signed-in Spotify session for this milestone.

## M4: Optional local service, only after M1-M3

If at least 90 minutes remain and the benchmark is trustworthy, implement a
small Python WebSocket service on `127.0.0.1`. Reuse the same alignment engine.
Define session start, PCM packets, acknowledgements, predictions, reset, and stop.
Validate sizes, sample rates, sequence/sample continuity, and session generation.
Bound queues; handle overload, cancellation, seek/track resets, duplicates, and
disconnects. Old-session predictions must not update a new track.

Exercise the service with deterministic replay and the controlled browser player.
If experimental extension integration is attempted, keep its normal capture mode
working. Never claim the live Spotify integration was tested using a fixture.
Save a next-day manual reload/capture task if personal browser access is blocked.

## Allowance resets and recovery

An allowance reset is not a documented guarantee that a stopped task restarts.
Use the reset time displayed in the account's usage dashboard; do not calculate
it as five hours after the moment an error appears. Weekly or other limits may
remain after a short-window reset.

Official pricing guidance says an active turn may continue after the usage limit,
subject to fair-use limits. Do not depend on that to complete the night or assume
subsequent Goal continuation turns will also be available. Persist checkpoints
before long work; preserve actual completed outputs if the coordinator stops.

Preferred route: one local Codex desktop chat/Goal, if supported, plus one
scheduled follow-up in the same chat shortly after the displayed reset time.
Use the existing project directory. Do not create a separate competing writer.
If the app cannot guarantee serialization, the original run must end before a
new coordinator starts. Leave any ambiguity as a recovery handoff, not a race.

The follow-up uses `RESUME_PROMPT.md`. It must honor completion, the original
absolute deadline, and existing jobs before launching anything. If allowance is
still unavailable, let that run fail/stop normally and wait for the user; do not
poll continuously, create recurring retries, switch accounts, or fall back to
paid API authentication.

During an allowance gap, a verified independent local batch can keep processing
its already-specified queue. No ongoing chat turns are needed for each audio
chunk. Result interpretation and new code changes wait for allowance to return.

Keep the computer plugged in, awake, connected, and the desktop app running.
No UI automation should be required overnight. Normal browser ChatGPT sessions
and web scheduled tasks do not directly access this local project or GPU.

### Current CLI caveat

Inspection during planning found `codex-cli 0.125.0`. Official Goals documentation
requires 0.128.0 or later. Also, `codex login status` failed to parse the existing
global config (`service_tier` value `default` was rejected). The desktop app is a
separate surface; this does not establish that it has either problem.

Do not depend on an unattended CLI coordinator until the user chooses that route
and a normal signed-in smoke run passes. Do not edit global config or silently
change speed/billing modes to make it work. A verified CLI could later support
`codex exec resume <exact-session-id>` at a known reset time; avoid `--last` when
other chats may be active. No CLI automation has been installed by this plan.

## Morning handoff and stopping

Write `docs/overnight/MORNING_REPORT.md`, using the supplied template, even if
only M0/M1 is complete. Update `STATE.json` atomically and append `RUN_LOG.md`.
Include implementation status, exact commands, results, errors, remaining jobs,
changed paths, and the next three decisions. Link raw evidence. State missing or
invalid measurements rather than guessing. Keep resumable partial work.

Finish when the required report/replay evidence exists, or at the fixed deadline.
If all remaining actions require user input, an account action, or unavailable
tools, write a concrete handoff. Spending time or allowance is not completion.

Later milestones, each gated by the preceding evidence:

1. Reliable service/extension integration and recovery tests.
2. A larger corpus and singing fine-tuning, if failure analysis supports it.
3. Measured inference optimization, concurrency/load testing, and cost estimates.
4. A capped deployment and recorded demo after user review.

## Official workflow references

- [Goals](https://developers.openai.com/cookbook/examples/codex/using_goals_in_codex)
- [Scheduled tasks](https://learn.chatgpt.com/docs/automations)
- [Usage limits and reset times](https://learn.chatgpt.com/docs/pricing)
- [CLI resume](https://learn.chatgpt.com/docs/cli/reference)
