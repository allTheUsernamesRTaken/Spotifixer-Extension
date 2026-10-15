# Spotifixer project context

## Broad goal

Build useful automatic lyric syncing for songs whose lyrics have no timestamps
in the Spotify web player. Spotifixer already fetches missing lyrics from
lyrics.com. Extend it so listeners can follow the current sung line, including
obscure songs. Start with English and the existing Chrome/Edge extension.

The owner wants substantial, defensible ML engineering and SWE experience for
their resume: a working feature, measured tradeoffs, maintainable code and
reproducible evidence. Difficulty is acceptable. Complexity, training and
infrastructure are useful when they solve a measured problem. Expected use is
personal/small scale, roughly 300 users, so ongoing cost matters.

## Ownership during an active autonomous build

Own the broad outcome. Research, implement, test, inspect failures, revise the
approach and continue. A completed benchmark/report or a failed model is an
intermediate result, not a reason to request "continue," offer the obvious next
action, or prepare another launch prompt.

Choose models, algorithms, experiments and architecture yourself. You may install
project-local dependencies, obtain appropriate public data, run bounded local
fine-tuning when justified, optimize inference, and integrate the local service
and extension. Revise earlier plans based on evidence. CTC is a candidate, not a
mandate. Do not stop at the first negative baseline or repeat uninformative work.

Make routine reversible decisions without permission. Ask only for information
or an action actually needed from the user, new spending/publication, or a
consequential tradeoff the context cannot resolve. Continue independent work
while waiting. Browser sign-in/permissions may require the user; controlled
playback and saved recordings allow most work to proceed.

## Product and evidence

The tested Spotify capture path supplies rendered audio received so far, not the
full/future song. Hosting does not change this. Keep first-listen predictions,
intentional playback delay, and cached timestamps after a completed recording
distinct. Investigate their tradeoffs without silently substituting an offline
demo for first-listen syncing. Do not bypass DRM or extract encrypted streams.

Reference annotations are for evaluation only. Measure predictions when actually
available, including compute/backlog, abstention and missed lines. Label offline,
oracle, synthetic, replay and live-browser results accurately. Previously
inspected recordings are development/regression data for future iterations.

The desired outcome is a reproducible, tested local feature with measured
quality, latency, failures and compute cost. Exercise capture through prediction
and highlighting, track changes, pause/seek, recovery and low-confidence fallback.
Establish defensible acceptance criteria; the old 85% coverage/<2 s targets are
provisional. Do not weaken scoring to declare success. Prepare economical
deployment when warranted; actual public rollout can await final approval.

## Continuity and resources

Read [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md) for current evidence and
pointers. Preserve dirty/untracked work and frozen benchmark receipts. Keep audio,
weights and large outputs ignored. Reuse the local Python/GPU setup first; isolate
incompatible dependencies. Use one agent and one heavy GPU job at a time. No paid
APIs/cloud, purchases, public rollout, pushes, account changes or external uploads
without authorization. Existing work-period caps are 5 GiB new downloads and
15 GiB new outputs; check free space.

Keep a compact checkpoint in PROJECT_STATUS.md: evidence, decisions, next action,
owned jobs/commands, outputs and the current work-period deadline. Reuse simple
resumable batches; do not build another orchestration framework. Historical
docs/overnight/STATE.json marks the first benchmark complete, not this feature.

Continue an active build until the feature is verified, its work budget ends,
or meaningful progress truly requires external input. Budget exhaustion leaves
an unfinished objective, not success. Follow native Goal lifecycle rules.
Instructions preserve context but do not themselves start a Goal, schedule work
or restart after usage resets. Scoped user requests and explicit stops take
precedence; this file does not turn every repository question into a build.
