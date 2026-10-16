SOFA track closed by owner on 2026-10-16; project redirected to training our own streaming alignment model, see AGENTS.md.

# Final SOFA checkpoint

Updated 2026-10-16T17:09Z. **Stopped by owner. Feature objective remains
incomplete.** No new model job or work on the redirected model was started after
the closure request. Do not execute the future-work commands in historical
checkpoints or resume SOFA adaptation.

## Shutdown and authority

- Native Goal **PAUSED** via update_goal at 17:07UTC, as explicitly requested.
  The feature is not marked complete.
- Same-chat continuation `spotifixer-reset-checkpoint` **DELETED** via the native
  automation tool. Its local automation.toml is absent; no continuation remains.
- At 17:08:52UTC, Windows process inspection found **zero Python processes**,
  nvidia-smi listed **zero CUDA compute processes**, and WSL listed **zero running
  distributions**. No owned helper, training, replay or verification job remains.
  Exact commands/output: [shutdown receipt](evidence/2026-10-16/sofa-shutdown-v1.json).
- Previous work-period deadline remains recorded for history:
  **Saturday October 17, 2026, 22:00 America/Toronto =
  2026-10-18T02:00:00Z, epoch1792288800**. The owner's explicit stop takes
  precedence; this deadline does not authorize restarting work.
- One agent; local compute only. No paid API/cloud, new downloads, external
  uploads, pushes or public rollout during closure. New-direction implementation
  has not begun. General project constraints remain in AGENTS.md.

## Completed validation and regression

The referenced `replay_sofa_heads.py` **exec18139 had already exited 0**:
all40 frozen validation predictions completed at 16:41UTC. Frozen MODEL-only
selection and all5 selected regression predictions/scoring also completed before
the owner's message, at approximately16:48UTC. No further selection/regression
run was needed.

- Selected **vocals_ctc**, MODEL line NLL21.1453. Other candidates:
  raw_ctc23.6215, vocals_edge25.8620, raw_edge26.5876.
  Silver coverage respectively3.73%,3.25%,5.44%,2.47%.
- Selected regression **failed all5 gates**. Human evaluation only, after all
  predictions froze; no human timing used for fitting or selection.
  Order jam01/jam02/fresh03/fresh08/new01: coverage
  **0/1.15/8.24/4.22/2.33%**; sung-only precision
  **0/2.43/19.84/14.48/11.28%**. Service+queue P95
  .337/.385/.344/.366/.421 seconds.
- Validation vocals queue peaked224.89s. MODEL-only zero-compute counterfactual
  improved selected coverage only3.73->3.85%; it is neither actual availability
  nor first-listen accuracy.
- Tracked receipts: `evidence/2026-10-16/sofa-head-validation-v1.json`,
  `sofa-head-causal-v1.json`, `sofa-queue-oracle-v1.json`.
  Original source snapshots, frozen events, evaluations and hashes remain intact
  in ignored `experiments/online-nus/results/sofa-head-*-v1/` directories.

## Work that had already run before the stop

Adaptation **exec22879 completed before the owner's message**, receipt timestamp
17:05:04UTC. Both stages ran2000 steps on existing64 training/10 weak-validation
songs with MODEL labels only. This records already-performed work, not authority
to continue the closed plan.

| Stage | Selected step | Weak validation loss | Selected state bytes | Peak allocated GPU bytes |
| --- | ---: | ---: | ---: | ---: |
| Head only | 2000 | 1.8901493 | 23,469 | 509,544,960 |
| Full model | 1900 | 1.7267433 | 406,054,989 | 2,070,048,768 |

No adapted lyric-quality validation, candidate selection, human regression or
serving promotion was run. Weak validation loss is not lyric accuracy.
States, training curves and frozen source remain locally preserved at
`experiments/online-nus/results/sofa-adaptation-v1/`.
Training receipt SHA256:
`2238abda0bdc12052878eeeee8264b35edcffa22905685f4b8839966af653ddb`.

Verification **exec21366 was launched before the closure instruction** and had
already exited0 by the first shutdown process inspection; its receipt was written
17:05:44UTC. Both selected states passed received-prefix future-replacement and
same-window head parity checks on an actual controlled-browser CSD capture, plus
the47-path boundary graph contract. This is a source/causality check, **not lyric
accuracy or authenticated live Spotify evidence**. No job was launched afterward.

Small receipts, curves, exact experiment/source hashes and memory observations
are archived under `docs/evidence/2026-10-16/sofa-adaptation-*` and
`sofa-adapted-contract-v1.json`. [Copy manifest](evidence/2026-10-16/sofa-closure-archive-v1.json)
checks that archived files are byte-identical to their originals. Large weights,
audio and original outputs remain ignored; nothing was deleted.

Pending adapted replay/scoring support, loader/verifier and line-boundary silence
mapping changes are committed as archived research. The adapted replay/scoring
path has not been exercised end to end. Original benchmark source snapshots are
preserved, including the previous line/silence mapping.

## Maintained feature and evaluation evidence

The shipped extension remainsv1.2.9. Existing completed-recording capture,
alignment and cached replay are separate from reliable first-listen syncing,
which remains unverified. No research model was integrated into the extension.
Earlier provider, helper and browser verification remains in the historical record.

The additive all-displayed-time precision metric passed10 focused evaluation
tests and preserved every preexisting score field across45 frozen reports.
Those checks finished before closure; no additional tests or experiments were
started for this checkpoint. Receipt:
`evidence/2026-10-16/display-precision-contract-v1.json`.

Free disk at shutdown:23,199,535,104bytes. The last full resource inventory
(16:52UTC, before the406MB selected full state) counted13,452,198,359 current new
bytes including downloads; this is a creation-time inventory, not cumulative
historical writes. No new download occurred during closure.

## Historical record

The exact prior checkpoint, including now-superseded jobs and proposed commands,
is preserved in [PROJECT_STATUS_20261016_1708.md](PROJECT_STATUS_20261016_1708.md).
Older checkpoint: [PROJECT_STATUS_20261016_0600.md](PROJECT_STATUS_20261016_0600.md).
**Those are archives, not continuation instructions. Stop here.**
