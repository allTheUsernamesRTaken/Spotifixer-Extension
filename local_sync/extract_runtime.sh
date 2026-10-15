#!/usr/bin/env bash
# Local extraction from the already installed image; no download or publication.
set -euo pipefail
vendor="$1"
output="$2"
cd "$vendor"
source ./path.sh
mkdir -p "$output/bin" "$output/lib" "$output/utils" "$output/conf" \
  "$output/exp_asru_PHON/chain/cnn-tdnn_sp" "$output/data/lang_asru_PHON_final_mirex/phones"
tools=(compute-mfcc-feats copy-feats compile-train-graphs nnet3-align-compiled linear-to-nbest lattice-align-words nbest-to-ctm)
: > "$output/library-sources.txt"
for tool in "${tools[@]}"; do
  executable=$(command -v "$tool")
  cp -L "$executable" "$output/bin/$tool"
  ldd "$executable" | awk '/=> \/kaldi_env\// || /=> \/opt\/intel\// { print $3 }' >> "$output/library-sources.txt"
done
sort -u "$output/library-sources.txt" -o "$output/library-sources.txt"
while IFS= read -r library; do cp -L "$library" "$output/lib/"; done < "$output/library-sources.txt"
# MKL loads CPU-dispatch libraries dynamically, outside the ELF dependency list.
for library in /opt/intel/mkl/lib/intel64/libmkl_avx*.so /opt/intel/mkl/lib/intel64/libmkl_def.so /opt/intel/mkl/lib/intel64/libmkl_mc*.so /opt/intel/mkl/lib/intel64/libmkl_vml_*.so; do
  if test -f "$library"; then cp -L "$library" "$output/lib/"; fi
done
for name in final.mdl tree; do
  cp "exp_asru_PHON/chain/cnn-tdnn_sp/$name" "$output/exp_asru_PHON/chain/cnn-tdnn_sp/$name"
done
for name in words.txt oov.int phones/disambig.int phones/word_boundary.int; do
  cp "data/lang_asru_PHON_final_mirex/$name" "$output/data/lang_asru_PHON_final_mirex/$name"
done
cp conf/mfcc_hires.conf "$output/conf/mfcc_hires.conf"
cp utils/int2sym.pl "$output/utils/int2sym.pl"
cp README.txt "$output/NUS-README.txt"
cp /kaldi_env/kaldi/COPYING "$output/Kaldi-COPYING"
