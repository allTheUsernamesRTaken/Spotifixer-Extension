# Local timestamp learning (development preview)

Spotifixer 1.2.9 can record the selected Spotify tab locally and generate lyric
timestamps for later listens. **The first listen still displays plain lyrics.**
This does not obtain future Spotify audio. No audio is uploaded and no paid API
is used. Current timestamps are estimates, with occasional alignment errors.

## Run in this existing checkout

From the repository root in PowerShell:

```powershell
./scripts/start-local-sync.ps1
# Equivalent explicit command:
& experiments/lyrics-alignment/.venv/Scripts/python.exe -S -m local_sync.server --runtime local_sync/.state/cpu-runtime-v2 --archive local_sync/.state/lexicon-archive-v1 --ffmpeg experiments/lyrics-alignment/.tools/ffmpeg/ffmpeg.exe
Get-Content local_sync/.state/helper-key.txt
```

This verified command needs standard Python, FFmpeg, WSL Ubuntu-24.04 and the
prepared local CPU runtime/archive. It does not import third-party Python packages
or invoke Singularity during learning. The runtime occupies 944,737,157 bytes;
the pronunciation archive occupies 417,256,912 bytes. These are CPU model assets,
separate from the extension package, with no remote inference service.

For reproduction, the older container path remains available by omitting
`--runtime`. That path needs Singularity and the released NUS AutoLyrixAlign bundle
under `experiments/lyrics-alignment/.tools/vendor/NUSAutoLyrixAlign`. The helper
never downloads assets automatically. The default selects the lossless archive
when present, otherwise the indexed backend. Both retain the original
pronunciations needed for a song; `--aligner archived` / `--aligner indexed`
select them explicitly. Their assets are already prepared in this checkout.

To extract the standalone runtime from the existing installed image in a fresh
checkout, run `python -m local_sync.prepare_runtime --output
local_sync/.state/cpu-runtime-v2 --deadline <absolute Unix deadline>`. Extraction
uses the installed image once; inference uses the extracted binaries and host
Ubuntu system libraries. The manifest records every file hash and is verified
before serving. Complete outputs are preserved; `--resume` augments an incomplete
owned output after validating its provenance. This is a local development setup;
redistribution of model/binary assets has not been approved or packaged.

After learning, saved timings can be served with only Python's standard library:

```powershell
& experiments/lyrics-alignment/.venv/Scripts/python.exe -S -m local_sync.server --cache-only
```

Stop the learning helper first; both use the same loopback port. Cache-only mode
uses the same key/cache, loads no model or third-party Python package, and refuses
new recordings immediately without creating an audio job. A missing or changed
track/lyric version retains plain lyrics. Restart the normal command when you
want to learn another song. The panel labels saved model estimates, provider
timestamps and learning for a later listen separately.

A fresh setup builds the ~1 GiB index once:

```powershell
& experiments/lyrics-alignment/.venv/Scripts/python.exe -m local_sync.fst_index --source experiments/lyrics-alignment/.tools/vendor/NUSAutoLyrixAlign/data/lang_asru_PHON_final_mirex/L.fst --index experiments/online-nus/.build/lexicon-index --deadline ([DateTimeOffset]::UtcNow.AddMinutes(10).ToUnixTimeSeconds())
```

Do not rebuild a complete index; the command preserves it. An interrupted build
can resume with `--resume`. Measured setup took 8.65 s with cached source files.
The older high-memory pipeline is available explicitly with `--aligner legacy`.
This preview still targets the current Windows checkout rather than a one-click
installation for other users.

The optional serving archive replaces the 4.18 GB pronunciation FST and 1.08 GB
offset index with 417 MB of independently compressed word subgraphs. It uses the
Python standard library and preserves all 207,299 words and original float32
weights. The archive builder refuses shared cross-word states rather than
approximating them. Original assets remain preserved for reproduction.

To prepare it in a fresh checkout, first compile
`experiments/cached-alignment/build_pronunciation_archive.cc` in WSL with
`g++ -O2 -std=c++17 -lz` (put `-lz` after the source argument), then run:

```powershell
& experiments/lyrics-alignment/.venv/Scripts/python.exe -m local_sync.pack_lexicon --source experiments/lyrics-alignment/.tools/vendor/NUSAutoLyrixAlign/data/lang_asru_PHON_final_mirex/L.fst --index experiments/online-nus/.build/lexicon-index --output local_sync/.state/lexicon-archive-v1 --builder experiments/online-nus/.build/pack-lexicon-v1 --deadline ([DateTimeOffset]::UtcNow.AddMinutes(10).ToUnixTimeSeconds())
```

Preparation verifies source/index hashes and records archive hashes. Complete
outputs are never overwritten. Readers verify the small index/core and each
decompressed word block before use. Three real multi-song subsets reproduce
the indexed FST bytes exactly; a captured CSD model run reproduces the CTM SHA
exactly. Preparation peak working set fell from 330 MB to 66 MB on that same
recording, with Linux child memory measured separately. This is a storage and
memory improvement without a model-quality change.

Reload the unpacked extension in Chrome or Edge (Chrome 116+). The permissions
enable explicit tab capture, its offscreen audio document, local settings and
loopback access. Open Spotify's lyrics panel, or the **Spotifixer** button beside
its Lyrics control. The separate button also works when Spotify already has a
native panel; native lyrics remain the default until you choose Spotifixer.
Once the helper key has been saved in the extension,
matching local timestamps load automatically when lyrics and duration are ready.
The extension retains up to 50 learned track/lyric versions within a 2 MiB local
timestamp cache. These versions replay without a running helper or helper key;
the helper is needed to learn new timings or import an older helper-only cache.
Storage keeps timestamp/text/profile data, never audio, keys or session IDs.
Exact track and supplied lyric text must match; duration tolerates at most100ms
of jitter. A miss or corrupt entry falls back to the helper or plain lyrics.
This lookup creates no capture session and never records audio. The popup says
that recording is off. Persistence remains local to this browser profile.

To learn a new song, open the extension popup, paste the helper key if needed,
and choose **Start local sync**. Provider-timed lyrics disable recording because
they can already highlight. During an existing capture, those songs are skipped;
learning can resume on a later song without provider timestamps.
While an explicitly started capture remains active, a new track can retain up to
12 seconds of received audio in memory while its lyric provider loads. The
buffer uses at most384kB and is discarded for provider timestamps, a changed or
unknown track, pause/seek, or expiry. Longer provider delays require restarting
the song. This does not start capture automatically or change first-listen output.
Restart the song from the beginning and let it
finish without interruption. When local alignment finishes, replay the song to
see its current line highlighted. The popup reports progress. **Stop** releases
capture; saved timings remain on disk and can load on a later panel/page opening.

Completed recordings wait in a bounded local queue when another song is aligning:
one active job and up to two waiting. Restarting the learning helper resumes its
queued completed recordings after validating their audio hashes and metadata.
Partial or changed recordings are rejected. Cache-only startup never resumes
learning, and older recordings outside this new queue are left alone. A job gets
at most three attempts after interruptions; retry files preserve earlier attempts.
The helper locks its state and the Linux model worker to prevent competing writers.
The local queue and audio are separate from the browser's timestamp cache.
If a playing tab supplies no audio packets for eight seconds, capture stops with
a retry message. Pausing after playback starts invalidates the attempt even when
the browser has not delivered its first audio packet.

Pausing or seeking during recording invalidates that attempt. Restarting the
song starts another attempt; interrupted recordings cannot enter the cache.
Cached highlighting supports pause and seek, clears in gaps and on track changes,
and keeps the original plain lyrics available. **Stop** releases capture. The
helper key stays in extension local storage; it is never sent to the Spotify page.

An authenticated read-only `/cache` lookup matches exact track and lyric text,
allowing at most 100 ms of Spotify duration jitter. It does not create or cancel
a learning session. Missing helpers and cache
misses retain plain lyrics. Requests are bounded, aborted on newer track requests,
and late responses cannot overwrite a newer track. Duration changes are observed
without adding playback polling to plain lyrics.

Natural completion can advance directly to another song. The recorder flushes
its last partial packet before switching tracks and trims the model input at the
old track's measured end, retaining the raw recording separately. Seeking to the
end with missing audio still fails. Packet/clock receipts and rejected capture
reasons stay in ignored local state for diagnosis.

The current Spotify progress range is an animation endpoint about one second
ahead of its displayed clock during playback. The client accounts for its
advertised animation duration and interpolates from received updates; it abstains
when those updates become stale. Its timing remains subject to DOM update jitter.

## Lyric providers

The v1.1 entry point assumed Spotify would open an empty native lyrics panel.
The October 15 live page instead disables its Lyrics control for missing lyrics.
The independent Spotifixer button handles that layout without modifying Spotify's
disabled button. It supports closing with Escape, returning keyboard focus,
replacing the footer, and changing tracks while a lookup is in flight.

LRCLIB is tried first when title, artist and duration are available. Exact
normalized title/artist and a duration within two seconds are required. Valid LRC
timestamps highlight without a helper; plain-only records remain available for
local timestamp learning. This is provider timing, separate from ML predictions.
Requests identify the extension, run sequentially with spacing, and persist
Retry-After cooldowns. See [LRCLIB API documentation](https://lrclib.net/docs).

Lyrics.com remains the next source. If it has no usable lyric block or fails,
AZLyrics is fetched as raw HTML from a bounded artist/song slug URL. Both visible
headings must match before the comment-marked lyric block is read. Remote scripts,
ads and other page markup are never inserted into Spotify. Source attribution
appears in the fallback panel. AZLyrics has irregular URLs for some versions;
those safely miss rather than displaying a different song.

Public providers may reject automated requests. The actual extension fetched
Fireflies from AZLyrics and displayed it inside signed-in Spotify in normal Edge.
Direct HTTP also succeeded; headless extension fetch redirected to b.azlyrics.com
and failed. Keep that environment-specific limit separate from the passing Edge
display check. No challenge or access restriction is bypassed.

The current learner requires English lyric lines without digits and a reliable
Spotify duration. Alternate performances/transcription mismatches and very early
vocals remain limitations. A captured prefix missing more than 750 ms is rejected;
unsupported timings and suspicious early boundaries abstain. These structural
checks are not calibrated model confidence. Automatic next-track recording may
need a restart if metadata/lyrics arrive after the start of the track.

## Evidence and checks

- `npx playwright test tests/extension-lifecycle.spec.js` automatically loads the
  real unpacked extension in an isolated Chromium profile, reloads the extension,
  closes/restarts Chromium with that profile, and verifies saved highlighting
  without helper/key/capture. Provider and helper inputs are synthetic fixtures;
  this complements the separately enabled actual-model capture roundtrip. The
  test uses Chromium's explicit extension-debugging interface only for its owned
  browser. It does not attach debugging to your normal Edge profile or automate
  a manual Edge installation reload. Real Spotify verification remains separate.
- v1.2.7: 77 browser checks pass, two opt-ins excluded. A separately enabled fresh
  model roundtrip passed47.1s, including closing/reopening lyrics during capture,
  then stopping the helper, removing its key from the isolated test profile and
  reloading into highlighted saved estimates. This proves the extension's local
  timestamp path in controlled Chromium; real Edge is still loaded with1.2.6.
- Detached lyric views release their timer and metadata observer; repeated
  attachment removes previous scroll handlers. Both regressions failed before
  the fix. Closing the panel retains the bounded transcript snapshot required
  for an explicitly started recording to finish.
- v1.2.6: 69 browser tests pass; two network/model opt-ins are excluded from the
  default run. The standalone actual-model capture/auto-next/cache/reload test
  separately passed in 40.3 s with Python site packages disabled. Local alignment
  took 7.51 s for that captured clip. This uses controlled Spotify-shaped markup.
- A matched 18-song comparison took 275.48 s with the standalone runtime and
  275.56 s with the container. Quality metrics match; no speed gain is claimed.
  An isolated source copy also aligned a real captured clip without the research
  tree, original vendor directory, container invocation or Python dependencies.
- Optional `--acoustic-outliers` withholds extreme low-score lines using a fixed
  within-song Tukey fence and a 5% cap. It gives 90.12% correct-line coverage and
  97.85% precision on 18 completed recordings; 33/754 lines are never acquired.
  All three artist cohorts pass the frozen 85%/95% gate, but improvement is driven
  mainly by one earlier difficult song. This is an experimental abstention rule,
  not calibrated confidence; the structural profile remains the default. No
  reference annotation is used to fit weights or choose per-song predictions.
- A corrected bounded 25-request cache-only benchmark measured 0.156 s startup,
  15.0 ms median lookup and 24.05 MiB peak Windows helper working set. Its HTTP
  serving PID matches the measured owned subprocess. An earlier 4.18 MiB result
  measured the venv launcher and is invalid for helper memory. CPU use was below
  counter resolution, not zero. Cache bytes remained unchanged and new recording
  was refused. These are local process measurements, not system-wide memory.
- Eight previously inspected regression songs: 93.36% correct-line coverage,
  99.23% accuracy while predicting; 15/358 lines never stably acquired.
- Eight additional artist groups selected before new inference: 88.54% coverage,
  94.90% accuracy while predicting; 5/293 lines never stably acquired.
- Indexed backend regression: 93.35% / 99.23% on the first eight, 88.53% / 94.91%
  on the second eight; the same complete normalized word sequences and missed-line
  counts. These are inspected regression sets, not new held-out results.
- Indexed eight-song pipeline times: 144.37/160.01 s versus the earlier
  443.19/338.01 s. Largest child RSS was 170/171 MiB; preparation-process peak
  working set was 335 MiB (separate measurements, not aggregate system memory).
- A fresh controlled capture/align/highlight round trip passed in 40 s, with
  8.31 s spent generating the captured clip's timestamps. A prior legacy run of
  the same source clip took about 370 s; recordings and filesystem conditions
  differ, so this is illustrative rather than an isolated speedup benchmark.
- These scores use completed recordings and an ideal cached playback clock.
  They do not measure first-listen performance or live Spotify latency.
- Real Chromium tab capture of a CSD singing recording has reached the local
  NUS aligner and produced a cache. Saved-cache replay has exercised highlighting,
  pause/seek, stop/restart and helper-failure capture release. The harness uses
  controlled Spotify-shaped markup.
- Signed-in Edge also completed a real Fireflies recording through automatic
  track advance, 31.99 s local alignment, cache and replay. Highlighting followed
  pause, actual progressbar seek and resume. Of 51 supplied lines, 48 received
  supported timings. This demonstrates the live integration, not general accuracy.
- Independent LRCLIB timings agree with 39 exactly matched whole lines: median
  absolute start difference .193 s, nearest-rank P95 1.113 s, max1.587 s. The
  other lines are unmatched/unscored; these provider timings are not manual
  annotations and never entered inference. See `provider_agreement.py`.
- A fresh v1.2.4 controlled singing test passed capture, natural auto-next,
  alignment, highlighting, stop/restart, page reload with automatic cache lookup
  and no recording, then helper-failure recovery in 47.2 s. The browser suite
  passed 62 tests with two opt-in checks skipped; 19 helper checks passed with
  the compiled-builder opt-in skipped (that check was separately verified).

Serving uses structural alignment checks, not calibrated model confidence. A
logistic risk experiment was rejected because its fitting used annotations
reserved for evaluation only. Its code and receipts are preserved under
`experiments/cached-alignment` for auditing; it is not loaded by the helper.

Versioned receipts are in ignored
`experiments/cached-alignment/results/{nus-eight-v1,nus-fresh-v1}/normalized-v2/`.
The indexed runs are `fast-indexed-eight-v3` and `fast-indexed-fresh-v3` alongside
them; the fresh browser run is `local_sync/.state/qa-1792089390695/`.
The strict converter mirrors the upstream normalization (including `makin'` to
`MAKING`) and records every change. It rejects different word sequences. Every
song and line remains in coverage, including failed or unsupported predictions.

```powershell
npm test
& experiments/lyrics-alignment/.venv/Scripts/python.exe -m unittest discover -s local_sync -p 'test_*.py' -v
# Opt-in actual installed-model roundtrip (several minutes; no network model API)
$env:SPOTIFIXER_MODEL_E2E='1'
npm test -- --grep 'real captured singing'
```

The helper binds only 127.0.0.1:43128, authenticates mutations/status, rejects web
page origins, and limits recording duration and packet size. Generated audio,
weights and job artifacts remain ignored. Cache identity includes exact track key,
duration and supplied lyric text. Model-generated training labels and reference
evaluation annotations are kept separate.
