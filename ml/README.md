# Streaming lyric CTC baseline

This package trains a torchaudio Emformer encoder with a character CTC head.
The two arms differ in learned encoder initialization: LibriSpeech weights or
fresh random weights. Scratch uses the same fixed signal-processing statistics,
not a learned speech feature extractor. The extension is unchanged.

## Data

Run `python -m ml.acquire --config ml/configs/data.yaml`. It visits the existing
artist-separated train/dev candidates, with one request sequence and at least
20 seconds between sources. The only current dataset manifest is
`artifacts/datasets/dali-v2/manifest.json`; it contains obtained/unavailable/
rejected/pending counts, recording hours, and eligible original lyric lines.
`--prepare-only` adopts already downloaded recordings without network requests.
Audio is 16 kHz mono PCM16 FLAC. Legacy WAV conversions are checked sample for
sample before the WAV and downloaded source media are removed.

The archive reader was copied from the old pipeline, with its restricted pickle
loader. Only explicitly allowed train/dev IDs reach it. Missing recordings keep
their original split, and no replacement audio is searched for. DALI times are
used as supplied; structural checks are not human timing verification.

Each example includes up to eight seconds of prefix audio to provide encoder
history. CTC loss is restricted to the supplied line interval, with a small
margin bounded by its neighboring lines. This is **context priming**: it gives
the streaming encoder history without asking CTC to transcribe that prefix.
The window also includes the actual right context required by the model.

`LengthBatchSampler` puts nearby lengths together after shuffling buckets, and
the collator pads each batch. This is **length bucketing**: it reduces padding
while giving every eligible line one visit per epoch. Audio windows are decoded
in DataLoader workers rather than caching the full collection in RAM.

## Models and runs

Prepared official assets live in `artifacts/models/emformer`. The normalization
and model interfaces follow the [torchaudio 2.8 bundle source](https://docs.pytorch.org/audio/2.8.0/_modules/torchaudio/pipelines/rnnt_pipeline.html)
and [encoder source](https://docs.pytorch.org/audio/2.8.0/_modules/torchaudio/models/rnnt.html).
FFT and normalization stay float32; the encoder uses bfloat16 mixed precision.
This is **automatic mixed precision**: it lowers activation memory and improves
GPU throughput while keeping the CTC log probabilities and loss in float32.

The optimizer is AdamW with gradient clipping and linear warmup followed by
cosine decay. These are standard controls for stable transformer training.
Tiny fits disable dropout and SpecAugment to isolate memorization; the real-data
throughput config enables both, including time and frequency masks.

From the private CSC project root:

```bash
sbatch --job-name=sf-tiny-pre --output=logs/ml-tiny-pre-%j.log \
  ml/submit.sh ml/configs/tiny_pretrained.yaml runs/ml-tiny-pretrained
sbatch --job-name=sf-tiny-scratch --output=logs/ml-tiny-scratch-%j.log \
  ml/submit.sh ml/configs/tiny_scratch.yaml runs/ml-tiny-scratch
sbatch --job-name=sf-profile --output=logs/ml-profile-%j.log \
  ml/submit.sh ml/configs/profile.yaml runs/ml-profile
```

Submit one at a time for long runs. The job requests one GPU, has a time limit,
and requests an early termination signal. To resume, submit the identical config
and run directory with `--resume` appended. `latest.pt` includes optimizer and
RNG state plus the epoch/batch position. `best.pt` contains model weights.
Each run saves its resolved YAML, git commit, data cohort, JSONL metrics,
TensorBoard events, GPU samples and checkpoints. Keep best weights locally.

The same evaluation entry point is used for every run:

```bash
python -m ml.evaluate --run runs/ml-tiny-pretrained
tensorboard --logdir runs
```

Tiny evaluation is explicitly training-set memorization. The gate is at most
1% CER on the same eight lines, with correct audio beating swapped and zero
audio on every line. It establishes that the pipeline can learn, not that it
generalizes. Non-tiny evaluation uses every eligible line in the run's saved
available-dev cohort; finalize that cohort before baseline comparisons.

The profile config measures two complete real-data passes, including the first
cold pass. It separately records loading, transfer, forward/backward, optimizer,
evaluation and checkpoint time, along with padding and GPU utilization.
Extrapolations to an unfinished dataset must be labeled estimates.

## Checks

`python -m pytest ml/tests -q` covers source sample clocks, test exclusion, CTC
feasibility, complete epoch coverage, batched padding invariance, frontend packet
invariance, and streaming/parallel agreement with future audio excluded.
