#!/usr/bin/env bash
set -euo pipefail
project="$1"
raw="$2"
if test -z "${3:-}"; then
  exec flock --exclusive "$project/experiments/cached-alignment/results/legacy-linux.lock" bash "$0" "$project" "$raw" locked
fi
vendor="$project/experiments/lyrics-alignment/.tools/vendor/NUSAutoLyrixAlign"
cd "$vendor"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
exec singularity exec --bind /mnt/c:/mnt/c kaldi.simg \
  "$project/experiments/online-nus/.build/stream-bottleneck-v2" \
  --feature-type=mfcc --mfcc-config="$project/experiments/online-nus/mfcc-deterministic.conf" \
  --frame-subsampling-factor=3 --frames-per-chunk=60 --acoustic-scale=1.0 "$raw"
