#!/usr/bin/env bash
set -euo pipefail
project="$1"
raw="$2"
map="$3"
probe="${4:-}"
if test "$probe" = -; then probe=""; fi
frames="${5:-60}"
if test -z "${6:-}"; then
  exec flock --exclusive "$project/experiments/cached-alignment/results/legacy-linux.lock" bash "$0" "$project" "$raw" "$map" "$probe" "$frames" locked
fi
vendor="$project/experiments/lyrics-alignment/.tools/vendor/NUSAutoLyrixAlign"
cd "$vendor"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
extra=()
if test -n "$probe"; then extra+=("--pdf-probe=$probe"); fi
exec singularity exec --bind /mnt/c:/mnt/c kaldi.simg \
  "$project/experiments/online-nus/.build/stream-emissions-v1" \
  --feature-type=mfcc --mfcc-config="$project/experiments/online-nus/mfcc-deterministic.conf" \
  --frame-subsampling-factor=3 --frames-per-chunk="$frames" --acoustic-scale=1.0 \
  --pdf-class-map="$map" "${extra[@]}" "$raw"
