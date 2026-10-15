#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
sample="${1:-en017a}"
case "$sample" in
  en001a|en007a|en017a) dataset=csd; destination="$root/results/autolyrix/$sample" ;;
  jam01|jam02) dataset=jamendo; destination="$root/results/jamendo/autolyrix/$sample" ;;
  *) echo 'Unsupported sample ID' >&2; exit 2 ;;
esac
cd "$root/.tools/vendor/NUSAutoLyrixAlign"
mkdir -p "$destination"
test -s "$root/.tools/autolyrix-input/$sample.wav" || { echo 'Run prepare_autolyrix.py first' >&2; exit 2; }
start=$(date +%s)
singularity exec --bind /mnt/c:/mnt/c kaldi.simg /bin/bash -c '
  set -euo pipefail
  # The upstream wrapper continues after failed commands. Run each stage with
  # error propagation, removing only its known generated files to prevent stale CTM reuse.
  rm -f exp_asru_PHON/chain/cnn-tdnn_sp/ali_test/ctm AlignedLyricsOutput/alignedoutput.txt
  python PreProcessing.py "$1" "$2"
  dos2unix data/test/text
  bash -e run_align.sh
  test -s exp_asru_PHON/chain/cnn-tdnn_sp/ali_test/ctm
  python ConvertCTMtoFiles.py
  cp AlignedLyricsOutput/alignedoutput.txt "$3"
' bash "$root/.tools/autolyrix-input/$sample.wav" "$root/.tools/autolyrix-input/$sample.txt" "$destination/words.txt"
end=$(date +%s)
printf '{"model":"NUSAutoLyrixAlign released Kaldi CNN-TDNN", "device":"cpu", "pipeline_seconds":%s, "preprocessing":"FFmpeg 16kHz PCM16 before upstream preprocessing", "runtime_definition":"complete singularity invocation including preprocessing, feature extraction, alignment and CTM export; excludes initial FFmpeg resampling"}\n' "$((end-start))" > "$destination/run.json"
