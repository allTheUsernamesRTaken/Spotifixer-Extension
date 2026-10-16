# First manual-data scratch fit

Start after the owner's positive report for all12prepared MUSDB checks. Keep
that report at its exact source/check hashes; no per-field exported verdicts,
whole-song certification or exact sung boundaries are inferred.

- Corpus:`results/musdb-corpus-v1`,74training songs/50artists,16development songs/
  10artists. 1,254text sections/2.48h plus635gap sections for training. Mixtures
  only as input. Original studio-vocal energy supplies explicitly weak activity
  targets, separately ablatable. Official test payloads/references remain sealed.
- Primary: incremental5.53M CNN/threeuniGRU, all learned acoustic weights fresh,
  character CTC plus.1activity loss. Up to8s no-grad causal priming,0dropout,
  fixed PCM scale/per-frame LayerNorm, AdamW(.0002CNN/.001heads,.01decay),
  clip gradient norm5, microbatch accumulation4, seed0. CPU4threads/FP32/TF32off.
- First bounded fit:10,000updates, evaluate/checkpoint every500updates. Maximum
  cumulative fitting wall time3600s for first invocation; stop/checkpoint at the
  earlier work deadline/free-space guard. Resume only same source/data/options;
  later cumulative cap may be increased within this work period after diagnosis.
  Output:`results/musdb-scratch-pilot-v1`. Actual throughput/exposure to be measured;
  capacity probe is not an epoch-duration or quality forecast. No paid run needed.
- Development uses fixed160evenly spaced sections. Checkpoints currently select
  mean dev training loss; it is a diagnostic selector, **not feature acceptance**.
  Compare dev text CER separately from gap loss. Blank collapse, nonfinite losses,
  source errors or train/dev divergence trigger diagnosis, not repeated blind fits.
- After establishing useful convergence, compare same incremental architecture
  with cached speech CNN kernels, all other learned weights fresh, same splits/
  objective/optimizer/priming/exposure. This isolates CNN initialization only.
  A full pretrained encoder is a separate capacity/architecture comparison; prior
  wav2vec2/MMS/singing-CTC failures remain archived relevant baselines.
- Nested25/50/74song training subsets are supported by`--song-limit`. Freeze model/
  tracker and compare held-out development highlighting at common display
  precision/latency before interpreting data scaling. Fixed updates and matched
  exposure/convergence answer different questions; report both. DALI expansion
  toward roughly200songs follows access and source audit, not a presumed benefit.
- Replay receives plain lyrics and audio packets only. Reuse availability-aware
  interval scoring and strongest NUS weighted-forward regression receipts. Measure
  first-listen coverage, all-display precision including gaps, backlog, abstention,
  missed lines, drift, seeks/repeats/recovery. Coarse MUSDB sections are **not sung-
  boundary highlighting gold**. Training loss/offline alignment cannot pass gates.

One agent/one heavy GPU job. Deadline remains2026-10-18T02:00Z. Preserve all
attempts/checkpoints; no rollout, upload or push authorized. Any paid cloud run
still requires a concrete maximum-charge plan and owner approval first.
