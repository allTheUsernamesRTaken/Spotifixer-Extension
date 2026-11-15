# Results

One row per run. Coverage is the share of sung time showing the correct line;
precision is the share of displayed time that is correct.

## Baselines (October 2026)

| System | Mode | Songs | Coverage | Precision | Notes |
|---|---|---|---:|---:|---|
| NUS/Kaldi pretrained aligner | Offline, full recording | 8 regression songs | 93.4% | 99.2% | What the extension's cached sync uses |
| NUS/Kaldi pretrained aligner | Offline, full recording | 8 other artists | 88.5% | 94.9% | |
| NUS/Kaldi pretrained aligner | Streaming | 5 seen songs | 68.9% | 61.5% | Mean of per-song values; the number to beat |
| Emformer, pretrained, 2,000 updates | Streaming | 5 seen songs | 27.3% | 40.1% | About 4.6 h of training audio; too small to conclude from |
| Emformer, scratch, 2,000 updates | Streaming | 5 seen songs | 16.1% | 24.3% | Same |

The five seen songs are a smoke test only. New runs are scored on the full DALI
dev set.

## Runs

| Date | Run | Train songs / hours | Init | Seeds | Dev CER | Offline line-start error | Streaming coverage / precision | Notes |
|---|---|---|---|---|---:|---:|---:|---|
| 2026-11-14 | Legacy tiny pretrained (job 24, completed before reset implementation) | 2 songs; 8 lines | Pretrained | 1 | — | — | — | Training memorization CER 0.62% at 600 updates; correct audio beats wrong/zero on 8/8. Diagnostic only; no full dev evaluation. |
| 2026-11-14 | Legacy tiny scratch (job 23, completed before reset implementation) | Same 8 lines | Scratch | 1 | — | — | — | Training memorization CER 72.2% at 1,000 updates; loss still falling. No architecture conclusion; no full dev evaluation. |
