# Singing model reproduction

These commands run from `experiments/lyrics-alignment` on Windows, using the
Python 3.11 CUDA environment described in README.md. No models were fine-tuned.
Inputs, checkpoints, repositories, generated subtitles and logs are Git-ignored.

## Python and checkpoints

```powershell
.venv/Scripts/python.exe -m pip install -r requirements-specialists.txt
.venv/Scripts/python.exe setup_specialists.py
.venv/Scripts/python.exe fetch_samples.py
.venv/Scripts/python.exe fetch_jamendo.py
```

`setup_specialists.py` pins upstream code revisions and verifies checkpoints
against [specialist_inventory.json](specialist_inventory.json). The original
baseline environment is recorded separately in `environment-lock.txt`; the
expanded, installed environment is in `environment-specialists-lock.txt`.
SOFA requires NumPy 1.24 and librosa 0.9; those versions were installed in the
experiment venv. PyTorch/TorchAudio remain 2.8.0+cu128. STARS ran with this pair,
despite upstream documenting an older environment. English OOV phonemes use
g2p-en, with substitutions recorded in each run.json.

```powershell
.venv/Scripts/python.exe run_suite.py --dataset csd --models sofa stars
.venv/Scripts/python.exe run_suite.py --dataset jamendo --models sofa stars base.en mms-fa
.venv/Scripts/python.exe separate_vocals.py
.venv/Scripts/python.exe run_suite.py --dataset jamendo-vocals --models sofa stars base.en mms-fa
```

`run_suite.py` executes each model job sequentially, saves its console log,
and evaluates complete outputs. Music-mix MMS-FA runs use 30-second acoustic
chunks with one-second context, followed by global CTC alignment. This reduces
memory use without supplying any reference lyric boundaries. Whole-recording
STARS runs increase the batch frame limit to 100000 and use one GPU/one item.

SOFA uses its published English v005 dictionary/checkpoint and raw `predict_step`
boundaries. Its optional breath detector and exporter gap adjustments are not
applied. STARS uses the published bilingual 300000-step checkpoint and upstream
inference pipeline, without word/phone duration inputs. MIDI file output is
disabled; other prediction heads still run. Its published config uses
Parselmouth pitch extraction while also loading RMVPE weights.

## AutoLyrixAlign in WSL

The released bundle contains an old Python 2.7/Kaldi environment. It ran here in
Ubuntu-24.04 WSL with SingularityCE 4.1.1, using CPU inference. The model bundle
downloads about 4 GB and extracts about 14 GB, excluding the bundled commercial
example and unrelated Kaldi examples. The graph loader used about 13 GB RAM;
upstream recommends about 20 GB available RAM.

```powershell
wsl -d Ubuntu-24.04 -u root --exec apt-get update
wsl -d Ubuntu-24.04 -u root --exec apt-get install -y singularity-container dos2unix
.venv/Scripts/python.exe setup_specialists.py --autolyrix
.venv/Scripts/python.exe prepare_autolyrix.py
$batchScript = (wsl -d Ubuntu-24.04 --exec wslpath -u (Join-Path (Get-Location).Path 'run_autolyrix_batch.sh')).Trim()
wsl -d Ubuntu-24.04 --exec bash $batchScript
.venv/Scripts/python.exe export_autolyrix_batch.py
.venv/Scripts/python.exe evaluate.py --predictions results/autolyrix
.venv/Scripts/python.exe evaluate.py --references input/jamendo --predictions results/jamendo/autolyrix
```

The shell wrapper binds `/mnt/c`, so keep this checkout on the C drive or adapt
that bind for another drive. AutoLyrixAlign shares its working directories:
run only one AutoLyrixAlign job at a time. The wrapper propagates errors and
removes the known generated CTM before running, preventing stale result reuse.

FFmpeg first resamples to 16 kHz PCM16, avoiding very slow non-power-of-two FFT
resampling in the bundled SciPy. Windows CRLF lyric files are normalized to LF.
The Python 2 helper calls upstream audio/text preparation, writes five utterances
to Kaldi's standard data files, and runs the released aligner unchanged. All
five utterances share one pronunciation-graph load. The exported batch runtime
is for the entire invocation, not a per-song measurement. It excludes the
initial FFmpeg conversion. The original OOV fallback maps unknown words to
`BREATH*`; the converter records this explicitly and validates every other word.

## Automatic coarse-to-fine refinement

Run raw-mix `base.en` first. Its model-predicted times define disjoint groups of
three lyric lines. Internal cuts are midpoints between adjacent coarse line
boundaries; outer edges have 1.5 seconds padding. SOFA/STARS then process the
separated vocals within those chunks. No reference timestamps are read by the
aligners. Changing these segmentation settings based on these results would
require a separate evaluation set before making general accuracy claims.

```powershell
foreach ($model in @('sofa', 'stars')) {
    foreach ($id in @('jam01', 'jam02')) {
        .venv/Scripts/python.exe "align_$model.py" --audio "input/jamendo-vocals/$id/audio.wav" --lyrics "input/jamendo-vocals/$id/lyrics.txt" --coarse-alignment "results/jamendo/base.en/$id/alignment.json" --output-dir "results/jamendo-vocals/whisper-$model/$id"
        if ($LASTEXITCODE -ne 0) { throw 'Refinement failed' }
    }
    .venv/Scripts/python.exe evaluate.py --references input/jamendo-vocals --predictions "results/jamendo-vocals/whisper-$model"
    if ($LASTEXITCODE -ne 0) { throw 'Evaluation failed' }
}
.venv/Scripts/python.exe summarize_results.py
```

The first overlapping-crop attempt produced conflicting word times across chunk
edges and was rejected by timestamp validation. The final disjoint-cut version
is scored without dropping, sorting, or replacing difficult words. STARS interval
spill from mel-frame padding is trimmed to the true crop duration; the maximum
allowed spill is computed from its frame multiple, hop and sample rate. The
number and size of those corrections are reported in run.json.
