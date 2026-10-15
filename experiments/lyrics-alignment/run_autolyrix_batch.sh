#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
cd "$root/.tools/vendor/NUSAutoLyrixAlign"
destination="$root/results/autolyrix-batch"
mkdir -p "$destination"
start=$(date +%s)
singularity exec --bind /mnt/c:/mnt/c --env "PYTHONPATH=$PWD" kaldi.simg /bin/bash -c '
  set -euo pipefail
  rm -f exp_asru_PHON/chain/cnn-tdnn_sp/ali_test/ctm
  python "$1/autolyrix_batch_data.py" "$1"
  dos2unix data/test/text
  bash -e run_align.sh
  test -s exp_asru_PHON/chain/cnn-tdnn_sp/ali_test/ctm
  cp exp_asru_PHON/chain/cnn-tdnn_sp/ali_test/ctm "$2/ctm"
' bash "$root" "$destination"
end=$(date +%s)
printf '{"model":"NUSAutoLyrixAlign released Kaldi CNN-TDNN", "device":"cpu", "batch_pipeline_seconds":%s, "batch_size":5, "preprocessing":"FFmpeg 16kHz PCM16 before upstream preprocessing", "runtime_definition":"one complete Singularity invocation for five recordings; excludes initial FFmpeg resampling; no per-song runtime attribution"}\n' "$((end-start))" > "$destination/run.json"
