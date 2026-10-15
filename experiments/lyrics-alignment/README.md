# Local lyric alignment experiment

Branch: `experiment/lyrics-alignment`.

The expanded singing-model evaluation is in
[SINGING_MODEL_RESULTS.md](SINGING_MODEL_RESULTS.md). It adds SOFA English,
STARS bilingual, AutoLyrixAlign, full Jamendo music mixes, vocal separation,
and coarse-to-fine refinement. Compact measured results and source attribution
are saved in [benchmark_summary.json](benchmark_summary.json).

This experiment takes a local recording and matching lyric text, then uses the
pretrained [stable-ts](https://github.com/jianfch/stable-ts#alignment) aligner to
estimate word and line timestamps. It is an offline speech-model baseline whose
accuracy on singing must be measured. It does not yet connect to Spotify or
implement streaming alignment.

## Setup on Windows

Use Python 3.11. The dependencies include a portable FFmpeg binary through
`imageio-ffmpeg`. If FFmpeg is not already on PATH, the runner copies that binary
to `.tools/ffmpeg` and adds it to PATH for its own process. No system installation
or persistent PATH change is needed.

Run from this directory:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128 --no-cache-dir
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force input
```

The command above installs the CUDA 12.8 PyTorch build tested on the local
RTX 4070 Laptop GPU. For CPU-only installation, replace the index URL with
`https://download.pytorch.org/whl/cpu`. These are
[official PyTorch distributions](https://pytorch.org/get-started/previous-versions/).
The validated PyTorch/TorchAudio pair is pinned to 2.8.0.

The first alignment downloads model weights into `.models/`; later runs reuse
them. `--device auto` is the default and selects CUDA when available. Pass
`--device cpu` to force CPU execution. Installed packages are recorded in
`environment-lock.txt` for reproducing this test environment.

## First test

1. Put a 20-60 second recording you have permission to process in `input/song.wav`
   (MP3 and other FFmpeg-supported formats also work).
2. Create `input/lyrics.txt` as UTF-8, with one sung line per line. Include only
   words audible in that exact recording, in performance order. Write repeated
   choruses out in full; remove labels such as `[Chorus]` and `(repeat x2)`.
3. Start with clear vocals and a known language before testing dense mixes.

```powershell
.\.venv\Scripts\python.exe align.py --audio input/song.wav --lyrics input/lyrics.txt --language en --model base
```

Outputs in `results/`:

- `alignment.json`: upstream word timestamps and segment data.
- `alignment.srt`: line subtitles for listening and visual review.
- `run.json`: model, library version, device, paths, and observed wall-clock times.
  Model loading/downloading and alignment are timed separately.

The script preserves the supplied line breaks. Load the recording and SRT in a
player that supports external subtitles, or compare the SRT timestamps against
the waveform in an audio editor. Inputs, results, and the environment are ignored
by Git within this directory. Reusing an output directory overwrites its results.
Model weights and the portable FFmpeg binary are also ignored.

## Reproduce the singing tests

`fetch_samples.py` downloads three English recordings from the
[Children's Song Dataset (CSD), Zenodo record 4785016](https://zenodo.org/records/4785016).
It uses HTTP byte ranges to extract selected ZIP members, rather than downloading
the full 1.85 GB archive. The recordings, lyric text, annotation files, hashes,
and source/license attribution are saved under `input/csd/`.

CSD is by Choi, S.; Kim, W.; Park, S.; Yong, S.; and Nam, J. (2020), KAIST.
It is licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The test uses isolated singing from one singer. It does not establish accuracy
on commercial music mixes, other singers, or other languages.

```powershell
.\.venv\Scripts\python.exe fetch_samples.py
foreach ($modelName in @('base', 'small', 'base.en', 'medium.en')) {
    foreach ($sampleId in @('en001a', 'en007a', 'en017a')) {
        .\.venv\Scripts\python.exe align.py --audio "input/csd/$sampleId/audio.wav" --lyrics "input/csd/$sampleId/lyrics.txt" --model $modelName --output-dir "results/$modelName/$sampleId"
        if ($LASTEXITCODE -ne 0) { throw "Alignment failed" }
    }
    .\.venv\Scripts\python.exe evaluate.py --predictions "results/$modelName"
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed" }
}
```

Reference line boundaries come from the first/last annotated syllable in each
lyric line. The downloader verifies that the flattened phoneme lines exactly
match the CSV's syllable sequence before constructing references. No reference
timings are passed into the aligner. `evaluate.py` checks that every expected
line is present in order and that timestamps are finite, within the recording,
and have nondecreasing word starts. It reports line-start and line-end errors
separately, plus zero-duration words; it does not impose an accuracy pass mark.

See [TEST_RESULTS.md](TEST_RESULTS.md) for the initial setup results and
[MODEL_COMPARISON.md](MODEL_COMPARISON.md) for the expanded six-checkpoint comparison.

## Compare CTC alignment models

The initial models are the original pretrained Whisper `base` and `small`
multilingual checkpoints (74M and 244M parameters) through stable-ts. The extended
comparison includes English-only `base.en` and `medium.en` (74M and 769M), using
the same attention/DTW alignment implementation. None are fine-tuned here.

`align_ctc.py` also evaluates two different pretrained checkpoints:

- TorchAudio `WAV2VEC2_ASR_BASE_960H`: English Wav2Vec2 ASR trained on LibriSpeech,
  with an external CTC forced-alignment step.
- TorchAudio `MMS_FA`: the multilingual alignment checkpoint from Meta's MMS
  project, also aligned with CTC. The checkpoint is CC BY-NC 4.0; see its
  [official documentation](https://docs.pytorch.org/audio/2.8/generated/torchaudio.pipelines.MMS_FA.html).

```powershell
foreach ($modelName in @('wav2vec2-base-960h', 'mms-fa')) {
    foreach ($sampleId in @('en001a', 'en007a', 'en017a')) {
        .\.venv\Scripts\python.exe align_ctc.py --audio "input/csd/$sampleId/audio.wav" --lyrics "input/csd/$sampleId/lyrics.txt" --model $modelName --output-dir "results/$modelName/$sampleId"
        if ($LASTEXITCODE -ne 0) { throw "CTC alignment failed" }
    }
    .\.venv\Scripts\python.exe evaluate.py --predictions "results/$modelName"
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed" }
}
```

Both CTC runners use the entire recording, normalized English text, and the same
reference/evaluation code as the Whisper runs. Wav2Vec2 uses uppercase letters,
apostrophes, and a word-separator token. MMS uses lowercase letters without
apostrophes or separator tokens. Word boundaries are grouped into the original
lyric lines. Time is mapped from emission-frame indices using audio duration
divided by emission count. No reference timings are supplied to either model.
The exported CTC boundaries receive no stable-ts silence adjustment or refinement;
stable-ts is used only to serialize the results and format subtitles.

The CTC API used here exists in the pinned TorchAudio 2.8 release and is deprecated
upstream; upgrading TorchAudio requires replacing that call. These runners are
English experiment code, not multilingual text normalization or streaming code.

## Evaluate before integrating

Manually mark at least 10 lyric-line starts, distributed across each test song.
Compare predicted versus marked times. Record median absolute error, the fraction
within 250 ms, missing/zero-duration words, and incorrectly placed verses. The
250 ms tolerance is a starting evaluation choice, not an accuracy claim. Keep
manual annotations fixed when comparing models.

Repeat with `--model small --output-dir results/small` and compare quality and
alignment time. Use different output directories to retain comparisons. Extend
the test set to instrumental intros, long held notes, rap, repeated choruses,
backing vocals, and imperfect lyric text. For claimed performance, retain the
recordings or identifiers, annotations, settings, and measured results.

A forced aligner can assign plausible timestamps to incorrect lyrics. A complete
output file does not establish accurate alignment. This initial runner does not
implement confidence-based rejection. Manual review is required for this test.

## What to try next

[SOFA](https://github.com/qiuqiao/SOFA) is designed for singing, but needs an
appropriate language-specific checkpoint and pronunciation configuration. Its
default examples use Mandarin pinyin; do not assume the default checkpoint will
align English lyrics correctly. Compare a suitable checkpoint against this
baseline once the initial test works.

For playback integration, convert validated output into line/word timestamps
and drive highlighting with the player's current position. Match the exact
recording/version and reset the display on seeks or track changes.

Streaming is a separate experiment: the model must maintain its position within
the lyrics across chunks, distinguish repeated passages, and recover after seeks.
An offline model processing a file in chunks is not automatically a live aligner.
