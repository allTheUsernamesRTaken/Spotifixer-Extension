#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.tools/vendor/NUSAutoLyrixAlign"
singularity --version
singularity exec --bind /mnt/c:/mnt/c kaldi.simg /bin/bash -c 'python --version; ls -l /kaldi_env/kaldi/src/nnet3bin/nnet3-align-compiled; free -h'
