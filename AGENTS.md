# Spotifixer: agent instructions

Reset by the owner on 2026-11-14. The previous instructions are archived at
`docs/archive/AGENTS_pre-reset_20261114.md`. They are history, not authority.
Do not read them, the dated `docs/PROJECT_STATUS_2026*.md` snapshots,
`docs/evidence/` or `docs/overnight/` unless the owner asks for a specific fact.

## Goal

A Chrome/Edge extension that highlights the current lyric line on Spotify web for
songs that have plain lyrics but no timestamps. Input: the full lyric text plus the
audio received so far (streamed, no future audio). Output: the current line, live,
on the first listen. English first.

The owner is a student building this for ML, infrastructure and software
engineering experience. The work must look like a normal ML project that another
engineer could read: a data pipeline, a training loop, tracked experiments,
learning curves, a results table and a deployed model.

## What exists

- The extension works: it fetches lyrics, captures tab audio, and highlights lines
  from cached timestamps. Leave it alone until there is a model worth integrating.
- An existing pretrained offline aligner (NUS/Kaldi) gives good timestamps after a
  full playthrough. That is the baseline, see `docs/RESULTS.md`.
- No trained model beats the baseline. Every October run was too small to conclude
  anything (minutes of training, hours of data). Treat those model families as
  untested, not rejected.
- DALI is on disk and partitioned by artist: 4,116 train, 507 dev, 585 test
  candidates in `artifacts/datasets/dali-v2/partitions-v1.json`.
- GPU access: `tiramisu.csclub.uwaterloo.ca`, two 96 GB GPUs, SLURM, workspace
  `/scratch/dz2guo/spotifixer`.

The plan and its phases are in `docs/PLAN.md`. Follow it in order.

## How to work

1. Scale before variety. Do not add a new architecture, loss or label type until
   the current baseline has trained on the full dataset until dev loss stops
   improving. A run shorter than one pass over the data proves nothing.
2. One change at a time against the current best run. State the hypothesis in one
   sentence before launching, and add one row to `docs/RESULTS.md` after.
3. Evaluate every run on the same full dev set with the same script. The test set
   is used once, at the end.
4. Say how many seeds a comparison used. Use three seeds for a headline claim when
   the run is cheap enough; otherwise label it single-seed.
5. Look at curves, not single checkpoints. Log train and dev loss throughout and
   judge a run by its curve.
6. If a model cannot memorize a handful of examples, that is an optimization bug
   (learning rate, warmup, normalization, a data bug). Fix it before scaling.
7. Keep these habits from the earlier work: artist-separated splits, a sealed test
   set, a tiny overfit check for each new pipeline, causality tests for streaming
   code, and honest reporting of failures.

## Engineering

- New ML code goes in `ml/` as a small package: `data.py`, `model.py`, `train.py`,
  `evaluate.py`, `configs/*.yaml`, `tests/`. One training script driven by config
  files, not a new script per experiment.
- `experiments/` is a frozen archive. Copy what is useful into `ml/` (DALI
  partitioning, audio acquisition, the Emformer wrapper, the streaming tracker and
  its scoring). Do not extend it or import from it.
- Training must use the GPU properly: a `DataLoader` with workers, padded batches
  grouped by length, mixed precision, augmentation such as SpecAugment, gradient
  clipping, warmup plus decay, and checkpoint/resume on SIGTERM. Bit-exact
  reproducibility is not required; a fixed seed and a saved config are enough.
- Track runs with TensorBoard (or W&B in offline mode). Each run directory holds
  its config, the git commit, logs and checkpoints.
- Do not create hash receipts, "frozen" or "amendment" JSON files, preservation
  contracts, or dated status snapshots. Git history is the record.
- Commit at meaningful units of work with ordinary messages.

## Compute and data

- Run GPU work through SLURM with a time limit and resumable checkpoints. Use one
  GPU for long runs. Use the second only for short jobs when it is idle; other
  club members share this machine. Nice long CPU work.
- Storage on the server: keep the project under 60 GiB and leave at least 100 GiB
  of shared scratch free. Scratch can be wiped, so keep the best checkpoints and
  all code locally. Keep at least 20 GiB free on the local drive.
- Store audio as 16 kHz mono FLAC. Delete downloaded source files after conversion.
- DALI is licensed for non-commercial research. Audio comes from the YouTube IDs
  DALI references, with no cookies, login, or replacement recordings.
- Prefer plain `ssh`/`scp`/`rsync` with the owner's SSH key once it exists. Until
  then `scripts/csc_remote.py` is acceptable. Never write a password into a file,
  command line or log.

## Boundaries

Ask the owner before: spending money, pushing to a remote, publishing or releasing
anything, changing accounts, uploading data anywhere except the private CSC
workspace, deleting old experiment code or results, or exceeding the storage
limits above. Do not bypass DRM.

## Reporting

- `docs/PROJECT_STATUS.md` stays under 60 lines: current phase, what is running
  (job IDs, paths), the latest numbers, and the next step. Overwrite it; do not
  keep dated copies.
- `docs/RESULTS.md` is the single results table.
- The owner is learning. When you make a design decision, add two or three plain
  sentences on what it is, its standard name, and why you chose it.
- At the end of each phase in `docs/PLAN.md`, stop and give the owner a report of
  15 lines or fewer with the numbers and the proposed next step. Long training
  runs do not need supervision between checks.
