#!/usr/bin/env bash
# Read-only use of the installed NUS model and standard Kaldi programs.
# Every output is private to this job; no mutable vendor data directories.
set -euo pipefail
vendor="$1"
output="$2"
cd "$vendor"
source ./path.sh
model=exp_asru_PHON/chain/cnn-tdnn_sp
lang=data/lang_asru_PHON_final_mirex
compute-mfcc-feats --config=conf/mfcc_hires.conf "scp:$output/wav.scp" ark:- | \
  copy-feats --compress=true ark:- "ark:$output/features.ark"
compile-train-graphs --read-disambig-syms="$lang/phones/disambig.int" \
  "$model/tree" "$model/final.mdl" "$output/L.fst" \
  "ark:$output/text.int" "ark:$output/graphs.ark"
score_options=()
if test -f "$output/score-acoustics.flag"; then
  score_options+=("--write-per-frame-acoustic-loglikes=ark,t:$output/frame-loglikes.txt")
fi
nnet3-align-compiled --transition-scale=1 --acoustic-scale=1 --self-loop-scale=1 \
  --frame-subsampling-factor=3 --frames-per-chunk=50 --use-gpu=no \
  --beam=200 --retry-beam=4000 "${score_options[@]}" "$model/final.mdl" \
  "ark:$output/graphs.ark" "ark:$output/features.ark" "ark:$output/ali.ark"
linear-to-nbest "ark:$output/ali.ark" "ark:$output/text.int" '' '' ark:- | \
  lattice-align-words "$lang/phones/word_boundary.int" "$model/final.mdl" ark:- ark:- | \
  nbest-to-ctm --frame-shift=0.03 --print-silence=false ark:- - | \
  utils/int2sym.pl -f 5 "$lang/words.txt" > "$output/ctm"
test -s "$output/ctm"
