# Project status

Updated 2026-11-14. Reset plan is authoritative.

Current phase: Phase 0 acquisition alongside Phase 1 training pipeline.
Owner approved implementation and tiny-fit debugging; no old run will resume.

## Running and retained work
- Local: existing DALI train downloader was active at the last inspection.
- Local: 86 train and 30 dev recordings, 7.58 hours at that inspection.
- Remote: inspect SLURM jobs 23/24 and their outputs before new training.
- SSH: owner installed a key and deleted the password file; use plain SSH/SCP.

## Latest results
- No full-data model comparison exists.
- Earlier tiny-fit checkpoint: pretrained 12% CER; scratch 98% CER at 400 updates.
- Both arms still need to pass the tiny memorization check.

## Next steps
1. Inspect current remote jobs, outputs and storage.
2. Build config-driven ml/ with batched loading, tracked runs and resume support.
3. Debug pretrained and scratch tiny fits while data acquisition continues.
4. Measure real-audio throughput and estimated epoch time.
5. Report Phase 1 when both arms memorize and throughput is measured.

Limits: one GPU for long runs; project below 60 GiB remote, shared scratch
free above 100 GiB, local drive free above 20 GiB. Test split remains sealed.
