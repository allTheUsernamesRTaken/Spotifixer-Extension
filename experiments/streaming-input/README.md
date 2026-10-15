# Streaming input feasibility

This is the first step toward online lyric alignment: establish what audio the
browser actually delivers and preserve its timing before adding a model. It is
a separate experimental extension. The main lyrics extension is unchanged.

See [measured results](RESULTS.md) for the live Spotify input check and the
song-clock defect it exposed.

## What is implemented

- An explicit toolbar click starts a maximum 30-second `chrome.tabCapture`
  recording of Spotify or the local test player.
- An offscreen document keeps playback audible and an AudioWorklet produces
  mono, 16 kHz, signed 16-bit PCM in one-second chunks. A final partial chunk is
  preserved. Each packet has sequence and sample indices, RMS, peak amplitude,
  and capture timing.
- Playback position, pause state, track title/link, and observable media events
  are sampled every 250 ms. Spotify uses its displayed progress control because
  a page media element may be an unrelated looping video. The rendered slider
  attribute retains milliseconds; the visible seconds display is a fallback.
  UI update frequency and audio buffering still limit their timing accuracy.
- The latest capture stays in the extension's IndexedDB. The results page
  exports a WAV and a JSON timing report. No audio is uploaded.
- A bounded receiver commits only a contiguous audio prefix, buffers reordered
  packets, and ignores duplicates. An offline replay checks that ordered,
  delayed/reordered, and duplicate deliveries reconstruct the exact captured PCM.

There is no WebSocket service or streaming model yet. Replay simulates delivery
order without sleeping; it does not measure network latency. A nonzero RMS
detects a signal, not intelligible vocals or alignment quality.

## Try the actual Spotify tab

Use a current Chromium browser; the manifest requires Chrome 116 or later for
service-worker stream IDs consumed by an offscreen document.

1. Open `chrome://extensions/` (or `edge://extensions/`), enable Developer mode,
   and select **Load unpacked**.
2. Choose this directory's `extension` folder, not the repository root.
3. Start a song in the Spotify **web player in that browser**. Playback on a
   phone or desktop application is outside this capture path.
4. On the Spotify tab, click **Spotifixer Capture Lab** in the Extensions menu,
   or press **Alt+Shift+Y**. The diagnostic tab opens automatically. Shortcut
   conflicts can be resolved on the browser's extension shortcuts page.
5. Let it finish or choose **Stop recording**. Save both **WAV** and **timing
   report**. A new recording replaces the previous one inside the extension.

The results page stays open after capture stops, and Spotify continues playing.
The page then says **Recording complete**, shows the duration, disables Stop,
and enables the export buttons. The automatic limit is 30 seconds of captured
audio; startup and buffering made completion take roughly 31 elapsed seconds
in the controlled test.

For a richer input check, pause, resume, and seek while recording. Review both
the audio signal and the playback snapshots. Silence or missing position data
is a failed input check that should be investigated before implementing ML.

Put exported files under the ignored `results/` directory, then run:

```powershell
node experiments/streaming-input/replay.mjs experiments/streaming-input/results/spotifixer-capture.json experiments/streaming-input/results/spotifixer-capture.wav
node experiments/streaming-input/analyze.mjs experiments/streaming-input/results/spotifixer-capture.json experiments/streaming-input/results/spotifixer-capture.wav experiments/streaming-input/results/spotify-analysis.json
```

Tab capture provides audio as it is rendered. This harness does not retrieve the
whole song, request future audio, or speed up Spotify playback. A sample's time
within a recording is not automatically its position in the song: pauses,
seeks, buffering, device changes, and track changes must be accounted for.

## Controlled verification

From the repository root:

```powershell
npm ci
npx playwright install chromium
npx playwright test tests/streaming.spec.js --workers=1 --reporter=line
# Or run all extension tests:
npm test -- --workers=2 --reporter=line
```

The integration test loads the extension in a disposable Chromium profile,
starts the real browser toolbar action, and captures a generated test tone via
the real `chrome.tabCapture` API. It exercises pause, seek, resume, and stop,
checks sound and silence, exports PCM, and runs all three replay profiles.
It does not substitute a fake microphone or mock the capture API.

A separate full-length integration test waits for automatic completion and
checks that the browser releases the capture stream and the UI enables exports.

The test removes Playwright's default `--mute-audio` argument, which otherwise
made tab capture silent. It uses `--enable-unsafe-extension-debugging` only in
the disposable automated profile to invoke the toolbar action through CDP.
The normal manually loaded extension needs no such launch flag.

Generated evidence is ignored by Git:

- `results/controlled-capture.wav` and `controlled-capture.json`
- `results/controlled-replay.json`
- `results/controlled-lab.png`
- `results/automatic-stop.json` and `automatic-stop.png`

For a manual controlled test, run
`node experiments/streaming-input/harness.cjs` and open
`http://127.0.0.1:43127`. The default fixture is generated locally. A singing
fixture is offered only if the earlier CSD benchmark input exists on disk.

## Next implementation

Build the streaming backend first, keeping this PCM contract as the input:

1. Add WebSocket sessions with sequence acknowledgements, bounded queues, and
   explicit resets on seek and track change. Exercise these using captured
   inputs before attaching Spotify.
2. Evaluate a rolling alignment window against known lyrics using only the
   audio prefix delivered so far. Compare against full-track forced alignment
   as an offline reference; the earlier offline scores do not establish online
   performance.
3. Measure line-start error, output delay, revision frequency, throughput,
   memory, and recovery after interruption. Include silence, repeats, missing
   lyric lines, and mid-song starts in the evaluation.
4. Add browser inference with ONNX/WebGPU only if a measured model-size,
   hardware-coverage, latency, or operating-cost result justifies it. It can
   reuse the input and evaluation harness instead of becoming a second initial
   implementation.

The useful engineering outcome is a measured system with clear failure
behavior. Bundling a model or calling an inference API alone does not establish
that a lyric synchronizer works.

## References

- [Chrome tabCapture API](https://developer.chrome.com/docs/extensions/reference/api/tabCapture)
- [Chrome offscreen API](https://developer.chrome.com/docs/extensions/reference/api/offscreen)
- [Chrome audio recording guide](https://developer.chrome.com/docs/extensions/how-to/web-platform/screen-capture)
- [Earlier offline model experiments](../lyrics-alignment/SINGING_MODEL_RESULTS.md)
