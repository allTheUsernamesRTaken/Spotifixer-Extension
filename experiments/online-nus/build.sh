#!/usr/bin/env bash
set -euo pipefail
project="$1"
name="${2:-stream}"
source_name="${3:-stream.cc}"
vendor="$project/experiments/lyrics-alignment/.tools/vendor/NUSAutoLyrixAlign"
output="$project/experiments/online-nus/.build"
mkdir -p "$output"
cd "$vendor"
singularity exec --bind /mnt/c:/mnt/c kaldi.simg /bin/bash -c '
  set -euo pipefail
  src=/kaldi_env/kaldi/src
  fst=/kaldi_env/kaldi/tools/openfst-1.6.7
  g++ -std=c++11 -O2 -DKALDI_DOUBLEPRECISION=0 -DHAVE_EXECINFO_H=1 \
    -DHAVE_CXXABI_H -DHAVE_MKL -I/opt/intel/mkl/include -I"$src" -isystem "$fst/include" \
    "$1/experiments/online-nus/$3" -o "$1/experiments/online-nus/.build/$2" \
    -L"$src/lib" -Wl,-rpath,"$src/lib" -L"$fst/lib" -Wl,-rpath,"$fst/lib" \
    -lkaldi-online2 -lkaldi-ivector -lkaldi-nnet3 -lkaldi-chain -lkaldi-nnet2 \
    -lkaldi-cudamatrix -lkaldi-decoder -lkaldi-lat -lkaldi-fstext -lkaldi-hmm \
    -lkaldi-feat -lkaldi-transform -lkaldi-gmm -lkaldi-tree \
    -lkaldi-util -lkaldi-matrix -lkaldi-base -lfst -pthread
' bash "$project" "$name" "$source_name"
