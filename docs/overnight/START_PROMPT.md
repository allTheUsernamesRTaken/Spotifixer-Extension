Work autonomously on Spotifixer in this local project:
C:\Users\danie\OneDrive\Desktop\Spotifixer-Extension

Use the selected GPT-6.1 Sol with High reasoning and Standard speed. Do not spawn
subagents, switch models, or change speed/billing settings. One agent should
implement, run, review, and report this work. Use local batch scripts for fixed
experiment jobs rather than additional model calls per song.

Read docs/overnight/PLAN.md, STATE.json, and RUN_LOG.md. Execute that plan, rather
than returning another plan. Start a Goal for its defined outcome if this Codex
surface supports Goals; otherwise carry the task through its milestones in this
run and leave a resumable checkpoint when it ends. Do not upgrade global tools
or change account settings just to enable Goals.

The first-night priority is a trustworthy causal streaming-alignment benchmark,
actual baseline results, and an inspectable local replay. Local service integration
is optional after those are complete. Use our installed models, local GPU, and
annotated recordings. No model training, paid cloud/API calls, public deployment,
pushes, external uploads, or changes to subscription/billing settings tonight.

Record an absolute deadline eight hours from the first launch, unless I supplied
an earlier deadline. Preserve it across continuation runs. Preserve all existing
modified/untracked work. Use one source-writing coordinator and one heavy GPU job
at a time. Do not run sub-agents by default.

First implement durable state/job manifests and per-song experiment checkpoints.
Write intended next actions before long tool calls. Use a fixed batch runner so
already-specified GPU experiments can run without an agent turn for every song.
Verify process survival before relying on a detached job, and bound its runtime.
Reuse completed outputs only when their input/code/config hashes match.

The model may see plain lyrics and received audio, never future audio or reference
timestamps. Measure prediction availability, revisions, abstentions, failures,
accuracy, delay, and compute. The earlier offline results are not streaming scores.
Keep experiments bounded and save an honest negative result if that is what we get.

Make reasonable reversible implementation choices without waiting for me. If one
part is blocked, record it and complete independent work. If usage is exhausted,
do not try to bypass the limit or switch to a paid API. A scheduled continuation
may resume from the files after my account's displayed reset time. Do not assume
the reset automatically starts a new turn.

Finish by creating docs/overnight/MORNING_REPORT.md and updating STATE.json and
RUN_LOG.md. I should be able to inspect what changed, run one reproduction command,
see actual results and failure cases, and understand the next decision.

Budget priorities: finish a small tested audio-plus-lyrics-to-predictions-to-report
path in the first allowance, then let a verified batch run independently during
any usage gap. After reset, inspect results, fix defects, finish the replay, and
perform a final review/checks before considering optional service work. Keep
recovery simple and log reads targeted. Cut optional scope before correctness,
maintenance, or verification. The fixed original deadline still applies.
