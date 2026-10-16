# Local lyric sync — October 15 work period

**Broad Goal unfinished.** Spotifixer 1.2.7 now has a working local timestamp
learning/cache feature. First listens remain plain; reliable first-listen sync
has not met the gate. The owner extended this period again to **02:00 UTC October
16 / 22:00 Toronto October 15**, superseding the original and prior extensions.

## Extended-period changes

v1.2.7 saves bounded timestamp copies in extension local storage: at most50
track/lyric versions and2MiB, exact text/track matching and <=100ms duration jitter.
Those versions replay without the helper or its key. The fresh actual-model
capture/close-view/reopen/auto-next/cache test passed47.1s, including killing the
actual serving helper process, removing its key in the test profile and reloading
to highlighted timestamps. Default browser suite77passes/2opt-ins skipped;
helper27passes/1compiled-builder opt-in skipped. Native Edgev126 was verified;
v127 still needs an extension reload for a new live check.

Closed cached panels now release rendering timers; reused output containers
remove old scroll handlers. These focused tests failed before the fixes.
scripts/start-local-sync.ps1 starts the prepared runtime or cache-only serving;
both launcher paths were health-checked then stopped. No helper/model job is
left running at the budget checkpoint. Deadline remains02UTC October16.

v1.2.6 keeps the separate Spotifixer view available alongside native lyrics and
skips unnecessary recording for provider-timed songs. The default browser suite
passes69checks with2opt-ins skipped. The actual-model standalone CPU helper
capture/auto-next/cache/reload test separately passed40.3s, with7.51s local
alignment. Python -S and an isolated-source model check verify that the serving
path needs no Python ML packages, research tree or container invocation.

The extracted CPU runtime is944,737,157bytes plus417,256,912bytes of pronunciation
archive. Matched18-song batches took275.48s direct and275.56s in the container;
quality metrics match, so there is no measured speed advantage. The benefit is
smaller serving assets and fewer installation/runtime dependencies. Model
redistribution remains unapproved; all original assets/results are preserved.
Cache-only serving needs just standard Python. A25request local measurement
found0.156s startup,15.0ms median lookup and24.05MiB peak Windows helper working
set with verified serving PID. The earlier4.18MiB figure measured the venv
launcher and is invalid for helper memory; the original receipt is preserved.
CPU below counter resolution is not zero work. Cache bytes were unchanged;
recording was refused.

v1.2.5 labels provider timestamps, locally saved estimates and learning for the
next listen separately. Its fresh capture/alignment/reload test passed40.3s;
64browser tests pass with2opt-ins skipped. Cache-only helper mode needs only the
standard library and refuses new recordings. A real48ms Spotify duration change
crossed the old rounding boundary and hid an existing cache; bounded neighboring
bin lookup now handles <=100ms while retaining exact track/lyric checks and
preserving old files. The regression failed before the fix and passes afterward.
After the owner's reload, actual signed-in Edge automatically loaded51AZLyrics
lines and the original ML timings without starting capture. It visibly showed
Estimated sync; paused seek to1:54 selectedline25. Earlier LRCLIB provider sync
and this real ML cache replay are separate observations.

A frozen annotation-free acoustic outlier experiment passed18-song cohort checks:
90.12%coverage/97.85%precision,33/754missed vs24baseline. It withholds lines below
the standard lower Tukey fence in their own song, capped at5%ofsupported lines.
The two newly selected artists scored93.10%/98.83%; pretraining overlap unknown.
Most improvement comes from one earlier difficult song; this is not a calibrated
probability or broad release validation. The optional --acoustic-outliers helper
profile reproduces all frozen decisions and passed the actual-model browser
roundtrip in40.0s. Existing caches/default structural profile are retained.

The causal stable-progress-floor experiment improved one development song but
locked onto the wrong position on another, collapsing73.1%coverage to3.6%.
It was rejected for serving. All failed predictions and timing receipts remain.

The helper now extracts exact song-specific pronunciations using a memory-mapped
state index, instead of materializing the 4.18 GB global NUS lexicon. The acoustic
model and pronunciation paths are unchanged. Eight-song pipeline times fell from
443.19/338.01 s to 144.37/160.01 s in recorded runs; filesystem conditions differ.
The Linux child's largest RSS was 170/171 MiB, with Windows preparation peak
335 MiB measured separately. Updated coverage/precision is 93.3524%/99.2336% and
88.5329%/94.9108%, with the same missed-line counts and full word sequences.
Front-end timing differs slightly, so CTMs are not byte-identical. A fresh
controlled capture-to-model-to-highlight round trip passed in 40.1 s, including
8.31 s local alignment. These are cached/offline results, not first-listen gains.

Signed-in Edge inspection identified a v1.1 compatibility failure: the actual
Spotify page disables its lyrics button for missing lyrics and creates no empty
panel. Spotifixer now supplies an independent accessible button/panel. Its footer
metadata links to an album for some music-video entries; sync identity now follows
the same href as the clock. The actual Fireflies lyric fetch from AZLyrics and
display in Spotify passed after the owner reloaded the unpacked extension.

LRCLIB is a metadata-checked source of existing plain/timed lyrics, separate from
ML-generated timings. Lyrics.com remains supported; AZLyrics raw HTML is the new
fallback when it fails. The public Lyrics.com Fireflies page explicitly lacked
lyrics. Direct HTTP and normal Edge returned AZLyrics lyrics. A headless extension
fetch redirected to b.azlyrics.com and failed; that opt-in network check remains
a recorded failure. No access restriction was bypassed.

Real signed-in Edge Fireflies capture subsequently completed through automatic
next-track playback. Its 229.336 received seconds produced 48 supported timings
among 51 supplied lines after 31.99 s local computation. Cached replay highlighted
the current line, held on pause and followed an actual progressbar seek/resume.
Independent LRCLIB timing comparison matched 39 complete lines monotonically:
median absolute start difference .193 s, nearest-rank P95 1.113 s, max1.587 s.
Unmatched lines remain unscored. This is provider agreement, not manual accuracy;
provider timestamps never entered inference. Audio and detailed receipts stay local.

The lossless pronunciation archive replaces 5.26 GB of source/index serving files
with 417 MB. Three real song-set subsets have identical FST hashes. Actual CSD and
Fireflies model runs reproduce the indexed CTM hashes exactly. Fireflies archive
preparation used 74.3 MB peak Windows working set versus 334.6 MB indexed; the
largest Linux child was 142796 KiB (separate, not aggregate memory). Originals
remain preserved; this changes storage/preparation, not model quality.

A fresh automatic-next-track test exposed an empty-tail race after a full final
packet. Its acknowledgement now finishes before track-epoch replacement, even
when the worklet has no partial tail. The focused regression fails on the old
code and passes with the fix. The failed QA recording is preserved. A fresh
actual-model/default-archive roundtrip then passed in 43.1 s. A resume-clock fix
also prevents the unchanged paused range value from briefly jumping back 1 s.

Current default browser suite: **62 passed**, two opt-in checks skipped. Nineteen
helper unit tests pass; the compiled archive builder also passed its separately
enabled roundtrip/shared-state-refusal test. v1.2.4 saved-cache lookup now needs
only the configured key and a running helper, with no audio capture gesture.
The fresh singing roundtrip including reload/cache-only replay passed in47.2s.
Missing helper/cache retains plain lyrics; read-only lookup leaves sessions alone.
Compact receipt: docs/evidence/2026-10-15/live-cache-and-archive.json.
Frozen older evidence below remains historical.

An acoustic-risk logistic model was fitted and evaluated with nested artist
folds, then rejected. That fitting violated the evaluation-only role of the
reference annotations. Its apparent gain is not accepted serving evidence; the
profile/code were moved out of local_sync, and no original Spotify cache changed.
The rejection receipt preserves the exact mistake and the candidate artifacts.
The frozen annotation-free CTC/NUS agreement experiment then completed all16songs
in143.91s, including21.40s shared loading, peak GPU1.012GB. Precision changed
97.1089% to97.1279%, coverage90.9734% to90.8896%, missed lines20 to21. Every gated
prediction was saved before references were opened. The tiny precision gain does
not justify the extra GPU dependency; this rule was not integrated.

After the owner's v1.2.4 reload, normal signed-in Edge fetched existing LRCLIB
timestamps for Fireflies (45lines), without recording. Paused seek from2:39 to1:54
changed line34 to21; resume advanced toline35 at2:44. Provider timing took priority,
so this is separate from the controlled cache-only replay verification.
Receipt: docs/evidence/2026-10-15/agreement-and-v124.json.

The extension captures only rendered tab audio received so far. An authenticated
loopback helper generates timestamps after an uninterrupted playthrough; later
listens highlight the cached line. It handles track identity, pause/seek,
interrupted recording, stale replies, malformed timings and helper failure.
Capture stops cleanly, and plain lyrics do not poll the playback clock while sync
is off. Native Spotify lyrics retain priority; this preview learns from
Spotifixer's fetched plain lyrics. No playback delay is added to the product.

## Quality and cost

| Test | Correct-line coverage | Accuracy while predicting | Unacquired |
| --- | ---: | ---: | ---: |
| Cached NUS, eight old regression songs | 93.36% | 99.23% | 15/358 |
| Cached NUS, eight additional artist groups | 88.54% | 94.90% | 5/293 |
| Actual browser cached playback, one four-line CSD clip | 90.91% | 100% | 0/4 |

The two song batches use completed recordings and an ideal cached playback clock.
All sung intervals and missed lines remain in the denominator. The additional
artist selection was frozen before inference; pretraining overlap is unknown.
These songs are now inspected regression data. Their 94.90% precision is below
the provisional 95% gate; this is not a declaration of release readiness.

The browser measurement samples actual highlight state every 50 ms during
continuous playback. Its clock/UI sampling uncertainty and small clean-singing
sample limit generalization. This is cached playback after a real captured
recording, not first-listen or signed-in Spotify evidence.

NUS took 443.19/338.01 s for the respective eight-song batches, with shared loading.
It remains a heavy legacy dependency (~13 GB RAM plus WSL/Singularity). One
captured 19-second clip spent about 370 s in the cold local pipeline. A smaller
GPU singing-CTC/separation alternative took 32.10/30.11 s per development song,
excluding shared loading, but reached only 82.58%/86.30% coverage and
92.19%/97.57% precision. It did not replace the tested default.

The strict converter mirrors upstream normalization such as trailing-apostrophe
expansion, records each transformation and rejects different words. It reproduces
the original eight-song coverage exactly. Unsupported lines remain abstentions;
no annotation boundary enters inference or conversion.

## ML iterations

- Raw causal Wav2Vec2, MMS and a singing-adapted CTC checkpoint failed the live gate.
  Packet resampling is tested against future-sample leakage.
- Causal separation at 240 ms updates caused backlog. One-second updates plus
  fixed-lag smoothing reached 61.1%/77.6% on two development songs with an explicit
  five-second audible delay **in replay only**. That mode is not integrated.
- Weak supervision uses plain lyrics and NUS-generated word boundaries, never
  reference annotations. Six old artists supply 609 training crops; two other
  artists provide 32 fixed silver-validation crops.
- A 14.2M-parameter, 600-step adaptation took 31.45 s, with 0.70 GiB peak PyTorch
  allocated memory. Silver-validation CTC loss improved 1.5596 to 1.5293. Matched
  raw causal coverage changed 0.27%/42.24% to 3.77%/54.56% on two development songs.
- An 85.1M-parameter, 2400-step run overfit (final validation loss 2.1250).
  The fixed rule selected no new checkpoint. Negative results are preserved.
- Local Whisper Turbo with unfiltered word timestamps and the unchanged lexical
  tracker scored 0.25%/1.02%. Service exceeded the one-second cadence (real-time
  factor ~1.42–1.45), with maximum delivery delays of 93–113 s. Matching itself
  took ~2 ms on representative windows. This candidate was not integrated.

No first-listen candidate meets 85% coverage, 95% precision while predicting and
<2 s acquisition P95 with all abstentions/misses retained. Training-loss
improvement is not presented as product-quality improvement.

## Verification and artifacts

The full browser suite passed 39 tests (slow model test opt-in). Later focused
checks passed for current manifest integration, highlighting, no idle polling,
stale replies and fallback. Eight helper/conversion tests and eight online
mechanics/scoring tests pass.

An actual-model Chromium test captured CSD singing, exercised pause/restart,
generated a cache through the installed NUS model, and checked replay, pause/seek,
stop/restart and capture release after helper failure on track change. A fresh
run passed; subsequent saved-cache runs checked the latest code and continuous
playback. The harness uses controlled Spotify-shaped markup. No Spotify tab was
open in the connected Edge session; updated signed-in Spotify remains unverified.

See [setup](../local_sync/README.md) and [compact evidence](evidence/2026-10-15/summary.json).
Full versioned outputs remain ignored under `experiments/*/results/` and
`local_sync/.state/qa-*/`. The ~22 KB browser archive contains only 12 runtime
files, with hashes; no audio, weights, keys or Python environments are included.
No paid API/cloud, external recording upload, public rollout or push occurred.
