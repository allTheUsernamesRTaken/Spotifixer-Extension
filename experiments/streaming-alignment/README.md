# Causal lyric alignment benchmark

Local Whisper `base.en` plus lexical sequence matching. No training, hosted API,
or timestamp prompting. Python is the existing lyrics-alignment virtualenv.
Run commands from the repository root in PowerShell.

```powershell
# Complete small path: received audio -> model -> evaluation -> replay
& experiments/lyrics-alignment/.venv/Scripts/python.exe experiments/streaming-alignment/reproduce.py

# Inspect the generated page (audio and data remain on disk)
Start-Process experiments/streaming-alignment/results/reproduction/replay.html

# Fixed development sweep, resumable only for matching inputs/code/config/weights
& experiments/lyrics-alignment/.venv/Scripts/python.exe experiments/streaming-alignment/batch.py --config experiments/streaming-alignment/configs/development.json --output experiments/streaming-alignment/results/development-final --deadline 2026-10-15T14:27:36+00:00
& experiments/lyrics-alignment/.venv/Scripts/python.exe experiments/streaming-alignment/report.py --batch experiments/streaming-alignment/results/development-final

# Entire saved overnight queue: development -> frozen choice -> fixed evaluation
# Inspect results/pipeline.json first; never start a competing coordinator.
& experiments/lyrics-alignment/.venv/Scripts/python.exe experiments/streaming-alignment/overnight_batch.py --deadline 2026-10-15T14:27:36+00:00

# Focused mechanics tests (no acoustic quality claims)
& experiments/lyrics-alignment/.venv/Scripts/python.exe -m unittest discover -s experiments/streaming-alignment -p test_streaming.py -v
```

The saved overnight deadline above is deliberately fixed. For later independent
runs, supply a new explicit ISO deadline; no heavy song starts in its last 30
minutes. `reproduce.py` defaults to a bounded two-hour job. Custom inputs use
`--audio PCM16.wav --lyrics plain.txt --references reference.json --output DIR`.
Only the evaluator receives the reference file; the model worker's arguments
contain audio, lyrics, window, output and deadline. Reference format is a JSON
array of `{text, start, end}` in lyric performance order. Times are seconds.

## Measurement contract

- WAV frames arrive at one-second endpoints, with a partial final packet. Each
  received packet is downmixed and independently resampled to 16 kHz. No future
  samples enter resampling or Whisper; packet-edge zero padding differs from a
  continuous resampler. The decoder receives at most 10/20/30 seconds of received
  PCM, every two seconds. It receives no lyric prompt and no previous transcript.
- The tracker locally aligns recognized tokens to supplied lyrics, retaining
  token/time anchors to distinguish repeated passages. It may abstain, jump, or
  revise a boundary. Lexical support and alignment scores are **not calibrated
  confidence probabilities**. Lyric changes, seeks and alternative versions are
  outside this uninterrupted-recording benchmark.
- The model loads locally and warms up on zeros before the simulated stream.
  Load and warmup wall times are reported separately. CUDA is synchronized around
  service timing. GPU memory is PyTorch peak allocated/reserved memory after
  warmup, not total device usage. No automatic model downloads are possible.
- Jobs run faster than wall-clock playback where possible. The simulated FIFO
  inference start is `max(audio_prefix_end, previous_available_at)`; availability
  is that start plus measured inference/tracker time and packet preprocessing.
  This includes queue backlog. File loading, event serialization, window-copy
  overhead, and player/network/capture latency are excluded. This is a causal
  **replay**, not a measurement of live Spotify latency.
- Correct-line coverage integrates seconds during **every annotated sung
  interval**, using only events available at the time. Overlaps count in each
  annotated interval. Before the first event and during abstentions no credit is
  awarded. Accuracy conditioned on predicting is correct sung time divided by
  predicted sung time; abstention rate uses all annotated sung time.
- Stable acquisition is the first correct run of at least one second within the
  line (or its full duration for shorter lines). Delay starts at annotation onset.
  Delay quantiles are conditional on acquisition; the number of unacquired lines
  is always reported. P95 is nearest rank. No missed line disappears from coverage.
- Jumps are changes of more than one lyric index between non-abstaining events.
  An incorrect jump lands outside the annotation active at availability. Backward
  transitions are also listed. Prediction during unannotated time is reported
  separately; it may include unannotated ad-libs as well as hallucinations.
- Boundaries are estimates emitted with a prediction. First-emitted and final
  revised errors are separate; final errors are retrospective. Corrections never
  rewrite earlier live coverage. Boundary emission coverage is reported too.
- The inspection slider extends past audio duration to expose delayed inference
  drain/corrections. After a fatal worker failure, coverage ends at the last
  completed event; the remaining sung time counts as abstention. Reference text
  and order must match the supplied plain lyrics.
- Real-time factor is sum of measured inference/tracker/preprocessing service
  divided by audio duration. End-to-end event delay is availability minus prefix
  end, not lyric acquisition delay. First prediction uses the same stream clock.

## Recovery and artifacts

The OS lock at `results/gpu.lock` permits one batch GPU worker. Atomic manifests
record command, PID, deadline, config/input/source/weight hashes and log paths.
Each event is flushed/fsynced; every tenth event also saves `progress.json`.
Each completed song has `run.json`, `evaluation.json`, a hash receipt and logs.
Reusing a song requires all hashes and complete output checks to match.
Interrupted or mismatched song directories are archived before rerunning.
The batch enforces a 20-minute UTC per-song limit and kills only its own process
tree. It rejects inference/preprocessing service longer than 120 seconds as
invalid timing, so a suspended host does not become a model speed measurement.
Source is snapshotted at launch; a source change prevents subsequent song starts.
On Windows the batch temporarily inhibits automatic idle sleep while active;
the process releases that request on exit. Manual sleep/shutdown can still stop
or invalidate the run. No persistent power setting is changed.

`report.py` bundles evaluated outputs and local WAV copies into an HTML replay.
Failed songs with available evaluation remain visible. A missing evaluation is
listed in summary rather than silently counted as successful. Raw audio, logs,
model outputs and source backups are ignored. Compact measured evidence can be
saved outside `results/` for review.

These recordings are a feasibility study. The two development mixes already
influenced earlier model choices; CSD is a smoke check. Pretraining overlap is
unknown. An additional fixed evaluation selection is only held out from the
current development sweep, not a claim about model training data.
