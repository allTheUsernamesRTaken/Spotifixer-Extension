# Launch autonomous feature work

Open this existing local checkout in the desktop app, select GPT-6.1 Sol / High /
Standard, and paste [START_PROMPT.md](START_PROMPT.md). Keep one agent writing to
the checkout. Ignored models, datasets and the virtualenv do not automatically
appear in a fresh worktree. Keep the laptop plugged in, awake, and the app running
for local jobs. Settle normal project permissions while awake.

Persistent context is the root [AGENTS.md](../../AGENTS.md); evidence and recovery
state are [PROJECT_STATUS.md](../PROJECT_STATUS.md). The agent owns model choice,
experiments, warranted local training, optimization, integration, testing and next
decisions. A benchmark/report is intermediate. Historical first-night PLAN/STATE
files do not restrict new work to that completed task.

## Continuation and allowance resets

The launch prompt requests a native **Goal** where available. Goals allow an idle
thread to continue toward an unfinished objective within its limits; repository
instructions alone do not provide that continuation mechanism. See
[official Goals documentation](https://developers.openai.com/cookbook/examples/codex/using_goals_in_codex).

Check the actual usage dashboard for reset times and weekly limits. If needed,
the agent should arrange and verify one local, same-chat scheduled continuation
after the displayed reset, using RESUME_PROMPT.md and the same deadline. Desktop
scheduled tasks can use local projects while the machine and app are running.
Web tasks cannot directly access this folder. If scheduling or same-chat
serialization is unavailable, record that limitation; do not invent success. See
[official scheduled-task documentation](https://learn.chatgpt.com/docs/automations).

A usage reset is not a verified restart trigger. Goals/schedules still depend on
account access and runtime availability. An active turn may continue at a usage
limit subject to fair use; that is not a guarantee of another turn. No paid API
fallback or credit purchase is authorized. Verified fixed local batches can save
progress independently. See [official usage guidance](https://learn.chatgpt.com/docs/pricing).

If automatic continuation is unavailable, recovery may need one manual resume.
That is a runtime limitation; ordinary engineering decisions should not need
another prompt. Use RESUME_PROMPT.md for recovery, not after each stage.

## Inspecting progress

Read PROJECT_STATUS.md for measured results, incomplete work and current jobs.
Expect reproducible commands, tested code, actual model results and a usable local
feature when feasible. At a resource stop the checkpoint should name unfinished
work and its exact next action. This documentation update has not launched a Goal
or schedule.
