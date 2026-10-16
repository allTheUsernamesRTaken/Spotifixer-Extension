#!/usr/bin/env bash
set -euo pipefail
project="$1"
output="$2"
vendor="$project/experiments/lyrics-alignment/.tools/vendor/NUSAutoLyrixAlign"
teacher="$project/experiments/cached-alignment/results/direct-eighteen-v1"
cd "$vendor"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
singularity exec --bind /mnt/c:/mnt/c kaldi.simg \
  "$project/experiments/online-nus/.build/prepare-phone-head-v1" \
  "$vendor/exp_asru_PHON/chain/cnn-tdnn_sp/final.mdl" \
  "$vendor/data/lang_asru_PHON_final_mirex/phones.txt" \
  "ark:$teacher/ali.ark" "ark:$teacher/features.ark" "$output"
singularity exec --bind /mnt/c:/mnt/c kaldi.simg \
  /kaldi_env/kaldi/src/nnet3bin/nnet3-compute --use-gpu=no \
  --frame-subsampling-factor=3 --frames-per-chunk=60 \
  "$output/features.raw" "ark:$output/input-features.ark" "ark:$output/bottleneck.ark"
