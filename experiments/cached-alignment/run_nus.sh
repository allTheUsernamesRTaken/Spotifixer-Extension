#!/usr/bin/env bash
set -euo pipefail
vendor="$1"
destination="$2"
if test -n "${3:-}"; then
  exec flock --exclusive "$3" bash "$0" "$vendor" "$destination"
fi
cd "$vendor"
# Preserve the prior mutable vendor CTM. Frozen benchmark copies are elsewhere.
ctm=exp_asru_PHON/chain/cnn-tdnn_sp/ali_test/ctm
if test -f "$ctm"; then cp "$ctm" "$destination/preexisting-vendor-ctm"; fi
singularity exec --bind /mnt/c:/mnt/c --env "PYTHONPATH=$PWD" kaldi.simg /bin/bash -c '
  set -euo pipefail
  rm -f exp_asru_PHON/chain/cnn-tdnn_sp/ali_test/ctm
  python "$1/source/nus_data.py" "$1/manifest.tsv"
  dos2unix data/test/text
  bash -e run_align.sh
  test -s exp_asru_PHON/chain/cnn-tdnn_sp/ali_test/ctm
  cp exp_asru_PHON/chain/cnn-tdnn_sp/ali_test/ctm "$1/ctm"
' bash "$destination"
