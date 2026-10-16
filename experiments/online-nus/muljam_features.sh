#!/usr/bin/env bash
set -euo pipefail
project="$1"
output="$2"
raw="$3"
lock="$project/experiments/cached-alignment/results/legacy-linux.lock"
if test -z "${4:-}"; then
  exec flock --exclusive "$lock" bash "$0" "$project" "$output" "$raw" locked
fi
vendor="$project/experiments/lyrics-alignment/.tools/vendor/NUSAutoLyrixAlign"
cd "$vendor"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
exec singularity exec --bind /mnt/c:/mnt/c kaldi.simg bash -c '
  set -euo pipefail
  source ./path.sh
  compute-mfcc-feats --config="$3" "scp:$1/wav.scp" ark:- |
    copy-feats --compress=false ark:- "ark:$1/mfcc.ark"
  nnet3-compute --use-gpu=no --frame-subsampling-factor=3 --frames-per-chunk=60 \
    "$2" "ark:$1/mfcc.ark" "ark:$1/bottleneck.ark"
' bash "$output" "$raw" "$project/experiments/online-nus/mfcc-deterministic.conf"
