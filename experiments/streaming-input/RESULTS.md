# Streaming input results

Measured locally on Windows on October 14, 2026, on branch
`experiment/lyrics-alignment`. Audio files and complete timing exports stay
under ignored `results/`; this document contains aggregate measurements only.

## Automated checks

`npx playwright test tests/streaming.spec.js --workers=2 --reporter=line`:
**5 passed** in 39.7 seconds. The streaming checks cover the Spotify clock
regression, PCM sample boundaries, bounded packet reordering and duplicate
handling, automatic cutoff, and real `chrome.tabCapture` against a generated
audio fixture. The integration checks exercise pause, seek, resume, manual
stop, automatic stop, export, and exact PCM reconstruction in three replay
profiles. The full suite also passed 30 tests before the automatic-stop
regression was added.

The full-length cutoff check records exactly 480,000 samples, waits for natural
completion without clicking Stop, and verifies that the browser has no active
tab capture, the offscreen session is inactive, Stop is disabled, and both
export buttons are enabled. The initial standalone run completed after 30.628
seconds of wall time; the latest parallel run took 31.240 seconds, including
startup and buffering. The results tab deliberately stays open. Completion is
now labeled **Recording complete** with the recorded duration. Progress writes
are serialized so an older recording update cannot overwrite completion.

The generated fixture uses a disposable Chromium profile. It does not establish
Spotify compatibility by itself; the following live capture is separate evidence.

## First live Spotify capture

The user loaded the capture lab into their signed-in Edge browser and started
it from the playing Spotify tab. The exported track was **Heaven Knows I'm
Miserable Now - 2011 Remaster** by The Smiths.

| Measurement | Result |
| --- | --- |
| Exported PCM | 30.000 seconds, mono, 16 kHz, 16-bit |
| Samples / packets | 480,000 / 30 |
| WAV size | 960,044 bytes including header |
| Quantized PCM RMS | 0.2507 on normalized full scale |
| Nonzero samples | 99.8425% |
| Input samples clipped during PCM conversion | 13 of 480,000 |
| Playback snapshots | 122 |
| Ordered replay | Exact PCM reconstructed |
| Delayed/reordered replay | Exact PCM; maximum 3 buffered packets |
| Duplicate replay | Exact PCM; one duplicate ignored |

Packet callback times were approximately 616 ms behind cumulative audio sample
time. This includes startup and buffering; it is **not** measured network,
speaker-output, or model latency. Non-silent PCM is evidence of capture, not a
measurement of vocal intelligibility or lyric-alignment accuracy.

### Timing defect found and fixed

The initial clock selected the first playing media element. This Spotify page
contained a **7.96-second looping VIDEO**, whose clock dropped from approximately
7.8 seconds to zero four times during the recording. The song identity stayed
the same. Reading the live page independently showed the song progress at
3:03 while that video was at 4.92 seconds.

The replacement reads Spotify's rendered progress control. Its `input.value`
property was also unsuitable: the `step="5000"` range rounded the value to
five-second increments. In one observation its value attribute was 211263 ms,
while its `.value` property was 210000 ms. The replacement reads the rendered
attribute, checks it against the range and visible elapsed time, and falls back
to displayed whole seconds. Video timing and media events remain diagnostic
fields rather than song timing.

A browser regression exercises this with a video and a slider whose property
rounds 183061 to 185000. The reported song position must remain 183.061 seconds,
fall back to 183 when the attribute disappears, and become unavailable when
neither song-progress source exists. UI timing still needs calibration against
audio delivery before it can support accurate highlighting.

## Second live Spotify capture

The user's `spotifixer-capture (1).json` and `.wav` exports contain **High and
Dry** by Radiohead, with status `complete` and no error:

- Exactly 30.000 seconds: 480,000 samples in 30 packets, 960,044 WAV bytes.
- PCM RMS 0.1816, peak 0.6950, 99.8473% nonzero samples, no clipped input samples.
- 122 snapshots use `spotify-dom-seconds`. Song position advances from 139 to
  170 seconds, with no backward jumps. This verifies the whole-second Spotify
  display path; millisecond-slider timing accuracy is not established by this
  capture.
- All three replay profiles reconstruct the exact captured PCM. Delayed/reordered
  delivery buffers at most three packets; duplicate delivery ignores one duplicate.

The complete analysis is saved locally as `results/spotify-second-analysis.json`.

## Scope of the result

The input path can capture rendered Spotify tab audio on this tested setup.
It does not fetch future audio or the full song in advance. The receiver and
replay checks are local transport scaffolding, without a network service.
There is no online lyric-alignment model or measured end-to-end sync quality
in this experiment yet.
