# Experimental first-listen helper

The extension's default local mode still learns a completed recording for later
listens. The experimental mode instead sends240ms received PCM packets to the
CPU acoustic model and lyric tracker. It does not generate a timestamp cache.
**Current scratch checkpoints are not useful enough for ordinary listening.**
The controlled browser round trip proves capture/transport/reset behavior, not
highlighting accuracy or Spotify catalog audio quality.

Run from the repository root, using an existing locally trained checkpoint and
a new ignored state directory:

```powershell
experiments/lyrics-alignment/.venv/Scripts/python.exe -X utf8 experiments/streaming-pilot/serve_stream.py --checkpoint experiments/streaming-pilot/results/mel-learning-controls-v2/checkpoint.pt --state experiments/streaming-pilot/results/local-live-session-v1 --deadline 1792288800
```

The helper prints its key-file path; the key itself is never printed. Reload the
unpacked extension after source changes. In its popup, enter that helper key,
check **Try live lyric sync (experimental)**, open plain lyrics and click Start.
Select the existing cache helper with the checkbox off when using its original
mode. A mode mismatch rejects before recording. Audio stays on127.0.0.1 and in
the ignored local state folder; no external model/API request occurs.

Pause, seeking, track changes and missing packets clear old acoustic/tracker
state. Received prediction envelopes carry track/capture/generation/sequence
identity; the renderer rejects stale responses and expires highlights within
two missing240ms packets. Repeated text cannot identify a unique chorus by time
alone; the tracker abstains. The current tracker thresholds remain experimental.

An opt-in controlled Chromium capture test runs the real worklet, local model/
tracker, background worker and content renderer against an already exposed CSD
recording. Provider requests and Spotify metadata are local fixtures; the test
does not play a Spotify catalog song. It exercises pause, seek/resume, metadata
track change and stop; metadata track change reuses the same fixture audio.

```powershell
$env:SPOTIFIXER_STREAM_E2E='1'
$env:SPOTIFIXER_STREAM_STATE='C:/Users/danie/OneDrive/Desktop/Spotifixer-Extension/experiments/streaming-pilot/results/live-capture-new-attempt'
$env:SPOTIFIXER_WORK_DEADLINE='1792288800'
npx playwright test tests/sync-live-roundtrip.spec.js
```

The test requires an unused43128 port, never replaces old state, and saves source
snapshots, captured PCM, actual model/tracker responses, sampled display events,
screenshots and a receipt. No nonempty highlight is required to pass plumbing;
report actual abstention separately. Synthetic prediction-envelope tests cover
visible highlight expiry and cannot establish model quality. All checks must
remain inside the work-period deadline.

The new dense-phone research model can use the same explicit experimental
transport. It requires its training-only statistics file so annotated silence
is handled by a phone HMM rather than a CTC blank:

```powershell
experiments/lyrics-alignment/.venv/Scripts/python.exe -X utf8 experiments/streaming-pilot/serve_stream.py --checkpoint experiments/streaming-pilot/results/nus-phone-ce-scratch-v1/best.pt --phone-statistics experiments/streaming-pilot/results/nus48e-phone-statistics-v1.json --state experiments/streaming-pilot/results/local-phone-session-new --deadline 1792288800
```

This model also fails ordinary-listening quality checks. Received lifecycle
tests validate model/statistics snapshot hashes, plain-text pronunciations,
pause/seeks, stale-packet rejection and absence of a timestamp cache. They do
not establish useful highlighting. Cached CMU/G2P text resources must already be
installed locally; no acoustic API or online lyric-timing lookup is used.

The same experimental helper also accepts the full-encoder40-class phone arms
(`emformer_dense_phone`). Use an inference-only frozen export to avoid copying
optimizer moments into a capture session. For example, the early scratch arm:

```powershell
experiments/lyrics-alignment/.venv/Scripts/python.exe -X utf8 experiments/streaming-pilot/serve_stream.py --checkpoint experiments/streaming-pilot/results/phone-encoder-100-pair-v1/scratch-inference.pt --phone-statistics experiments/streaming-pilot/results/nus48e-phone-statistics-v1.json --state experiments/streaming-pilot/results/local-native-phone-session-new --deadline 1792288800
```

Its original training-only duration statistics are converted to the native40ms
grid with the same policy as received replay. Both original and derived hashes,
conversion source and text-pronunciation provenance are saved. Native clock and
silence semantics are validated before capture. Cached attention/audio/HMM state
clears on seek, dropped packets and pause/resume; track replacement invalidates
the old session. Ten focused helper/session tests pass, including a real63.648M
random-fixture encoder. That proves the new loader/control path, not learned
highlighting or a new browser capture result. Both100update trained encoder
replays still fail badly; these arms remain explicit experiments.
