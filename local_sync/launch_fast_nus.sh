#!/usr/bin/env bash
set -euo pipefail
vendor="$1"
output="$2"
if test -n "${4:-}"; then
  # The Linux child owns this lock too. A Windows helper crash cannot release
  # it while an orphaned WSL model process is still finishing its old attempt.
  exec flock --exclusive "$4" bash "$0" "$vendor" "$output" "${3:-container}"
fi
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
