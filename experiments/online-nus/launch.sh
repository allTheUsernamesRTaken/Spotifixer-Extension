#!/usr/bin/env bash
set -euo pipefail
project="$1"
output="$2"
chunk_frames="${3:-24}"
beam="${4:-200}"
scores="${5:-false}"
binary="${6:-stream-v3}"
consonant="${7:-0}"
vowel="${8:-0}"
memory="${9:-0}"
max_active="${10:-10000}"
commit_lag="${11:-0}"
commit_stability="${12:-1.5}"
forward="${13:-false}"
word_times="${14:-false}"
known_duration="${15:-0}"
original_weights="${16:-false}"
model_path="${17:-}"
vendor="$project/experiments/lyrics-alignment/.tools/vendor/NUSAutoLyrixAlign"
commit_options=()
forward_options=()
if test "$forward" = true; then
  forward_options+=("--forward-mass=true")
fi
if test "$original_weights" = true; then
  forward_options+=("--original-forward-weights=true")
fi
word_time_options=()
if test "$word_times" = true; then
  word_time_options+=("--partial-word-times=true" "--word-boundary-file=$vendor/data/lang_asru_PHON_final_mirex/phones/word_boundary.int")
fi
duration_options=()
if test "$known_duration" != 0; then
  duration_options+=("--known-duration=$known_duration")
fi
if test "$commit_lag" != 0; then
  commit_options+=("--commit-lag-words=$commit_lag" "--commit-stability=$commit_stability")
fi
cd "$vendor"
model_path="${model_path:-$vendor/exp_asru_PHON/chain/cnn-tdnn_sp/final.mdl}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
exec singularity exec --bind /mnt/c:/mnt/c kaldi.simg \
  "$project/experiments/online-nus/.build/$binary" \
  --feature-type=mfcc --mfcc-config="$vendor/conf/mfcc_hires.conf" \
  --frame-subsampling-factor=3 --frames-per-chunk="$chunk_frames" \
  --acoustic-scale=1.0 --beam="$beam" --lattice-beam=15 --max-active="$max_active" --score-memory="$memory" \
  --endpoint-scores="$scores" \
  "${commit_options[@]}" \
  "${forward_options[@]}" \
  "${word_time_options[@]}" \
  "${duration_options[@]}" \
  --consonant-max="$consonant" --vowel-max="$vowel" --phone-symbol-table="$vendor/data/lang_asru_PHON_final_mirex/phones.txt" \
  "$model_path" "$output/graph.ark"
