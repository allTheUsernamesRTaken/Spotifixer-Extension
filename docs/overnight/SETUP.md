# Launch and resume the overnight run

These instructions prepare a local run; no schedule has been created yet. Use
the Codex desktop app on this Windows computer unless you choose and verify a
different execution surface.

## Before bed

1. Open a fresh local Codex desktop chat in this same project checkout. The saved
   prompt and plan provide execution context without the full planning chat.
   Keep the existing checkout because the experiment code, inputs, models, and
   environment are partly untracked or ignored; a fresh worktree omits them.
   A normal browser ChatGPT chat does not have these files or your GPU. Stop
   other agents writing to this checkout. Use this execution chat for the resume.
2. Check your account's usage dashboard and note its exact next reset date/time.
   Check for a separate weekly restriction. This plan cannot inspect your
   allowance or guarantee that the next short-window reset restores access.
3. Keep the machine plugged in, awake, and connected; leave the desktop app open.
   This run uses scripts and controlled browser tests, so unattended personal
   browser UI control is unnecessary.
4. Select **GPT-6.1 Sol**, **High reasoning**, and **Standard speed** if available.
   The prompt requests one agent, without subagents. Fast mode currently consumes
   included subscription allowance at 2.5 times the Standard rate; Ultra uses
   subagents. Both work against this allowance-constrained first-night plan.
   Check that the selected model is available on your subscription and that the
   project's normal permission configuration lets the intended local commands
   run. Do not switch to API billing or bypass security controls to avoid a
   prompt. Account actions and permissions should be settled while you are awake.
5. If available, prepare a one-time scheduled continuation in the same local
   project/chat for ten minutes after the displayed reset time. See below. It
   must not start a separate writer while the original run is active. If this
   cannot be ensured, use a manual continuation rather than overlapping runs.
6. Paste the entire contents of `START_PROMPT.md` into that chat. Add your exact
   morning deadline if it is less than eight hours away. Allow the agent to
   complete the preflight and durable-job setup before leaving it unattended.

## Post-reset continuation

Use the desktop app's Scheduled flow to configure the local project and actual
date/time. If supported, have the follow-up return to the same chat. Use a
one-time task, not an indefinite recurring retry. Confirm the app shows the
intended project, execution surface, date, and timezone.

Suggested task-creation request (replace the bracketed time):

> Schedule one follow-up in this same local Spotifixer chat at [exact reset time
> plus ten minutes, including date and America/Toronto timezone]. Use the project
> C:\Users\danie\OneDrive\Desktop\Spotifixer-Extension. Its prompt is to read and
> follow docs/overnight/RESUME_PROMPT.md. Continue the existing run only when its
> coordinator is idle; never start a competing source writer or duplicate job.
> Honor docs/overnight/STATE.json's original deadline. If the work is complete,
> only report the existing results. If usage is still unavailable, stop rather
> than repeatedly retrying or buying credits.

Scheduled task availability and same-chat/local selection depend on your app and
workspace. If those controls are unavailable or cannot be verified, do not assume
a web scheduled task can reach your local project. The reliable fallback is to
paste `RESUME_PROMPT.md` manually after the account resets. A verified detached
batch may still finish its fixed experiment queue during the allowance gap.

A reset restores allowance according to account limits; it is not itself a
documented automatic restart trigger. Goals support sustained continuation while
active and within budget, and can stop at limits. A follow-up is an independent
attempt, not a way around those limits.

Official pricing guidance says an active turn can continue at a usage limit,
subject to fair-use limits. This is not a guarantee of further Goal turns or an
automatic post-reset restart. The durable checkpoints and batch runner remain
necessary. Two five-hour windows do not guarantee ten hours of active model work.

## CLI alternative

The installed CLI inspected during planning is 0.125.0. Its help lists
`codex exec resume <SESSION_ID> [PROMPT]`, but `codex login status` failed on an
incompatible global-config value. Official Goals documentation specifies 0.128.0
or later. Do not build tonight's recovery around that CLI without resolving the
version/config issue and testing a signed-in normal run first. No configuration
or package installation was changed during this planning task.

If you later choose a CLI runner, use an exact session ID, persist stdout/stderr
and final output, and schedule at most one bounded resume after the account's
actual reset time. Run a smoke check before leaving it unattended. Do not use
`--last` across multiple active chats, infinite retry loops, or paid API fallback.

## In the morning

Read `MORNING_REPORT.md` if the run created it, then `STATE.json` and `RUN_LOG.md`.
An absent report means the run did not complete its handoff; it does not establish
that all earlier work failed. Check saved per-song results and job manifests.
Use `RESUME_PROMPT.md` to recover valid partial work instead of starting over.

The morning deliverable is evidence: executable code, real predictions, a replay,
tests, failures, and the next decision. A fine-tuned production service is a later
milestone, not a promise for the first night.

## Official references checked October 15, 2026

- [Scheduled tasks](https://learn.chatgpt.com/docs/automations)
- [Goals and stopping conditions](https://developers.openai.com/cookbook/examples/codex/using_goals_in_codex)
- [Current usage/reset information](https://learn.chatgpt.com/docs/pricing)
- [CLI commands](https://learn.chatgpt.com/docs/cli/reference)
