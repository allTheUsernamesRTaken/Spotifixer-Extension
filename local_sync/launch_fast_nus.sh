#!/usr/bin/env bash
set -euo pipefail
vendor="$1"
output="$2"
cd "$vendor"
if test "${3:-container}" = direct; then
  exec /usr/bin/time -v bash "$output/source/fast_nus.sh" "$vendor" "$output"
fi
if test -x /usr/bin/time; then
  exec /usr/bin/time -v singularity exec --bind /mnt/c:/mnt/c "$vendor/kaldi.simg" \
    bash "$output/source/fast_nus.sh" "$vendor" "$output"
fi
exec singularity exec --bind /mnt/c:/mnt/c "$vendor/kaldi.simg" \
  bash "$output/source/fast_nus.sh" "$vendor" "$output"
