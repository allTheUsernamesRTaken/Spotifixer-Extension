#!/usr/bin/env bash
set -euo pipefail
project="$1"
output="$2"
model_path="${3:-}"
vendor="$project/experiments/lyrics-alignment/.tools/vendor/NUSAutoLyrixAlign"
cd "$vendor"
singularity exec --bind /mnt/c:/mnt/c kaldi.simg /bin/bash -c '
  set -euo pipefail
  source ./path.sh
  model=exp_asru_PHON/chain/cnn-tdnn_sp
  model_file="${2:-$model/final.mdl}"
  lang=data/lang_asru_PHON_final_mirex
  lexicon="$lang/L.fst"
  if test -f "$1/L.fst"; then lexicon="$1/L.fst"; fi
  if test -f "$1/lexicon.txt"; then
    utils/make_lexicon_fst.pl "$1/lexicon.txt" 0.5 SIL > "$1/L.txt"
    fstcompile --isymbols="$lang/phones.txt" --osymbols="$lang/words.txt" \
      --keep_isymbols=false --keep_osymbols=false "$1/L.txt" | \
      fstarcsort --sort_type=olabel > "$1/L.fst"
    lexicon="$1/L.fst"
  fi
  compile-train-graphs --transition-scale=1 --self-loop-scale=1 --read-disambig-syms="$lang/phones/disambig.int" \
    "$model/tree" "$model_file" "$lexicon" \
    "ark:$1/text.int" "ark:$1/graph.ark"
' bash "$output" "$model_path"
