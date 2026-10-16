# Spotifixer

Missing lyrics and optional local timestamp learning for Spotify's web player in
Chrome/Edge. Spotifixer checks LRCLIB, Lyrics.com and raw AZLyrics HTML, verifies
the song metadata, and displays text in a separate accessible lyrics view.
Provider timestamps highlight immediately. Songs with plain lyrics can be learned
locally during one complete playthrough, then highlight automatically on later
listens. **The first listen stays plain.** Saved model timestamps are estimates.

This started as a high school extension that fetched Lyrics.com text. The current
local learner is a development preview; reliable first-listen ML syncing remains
unfinished. [Current evidence and work state](docs/PROJECT_STATUS.md) distinguish
live Spotify checks, controlled-browser tests and offline/replay model results.

## Use the local preview

1. Load this folder with **Load unpacked** in Chrome/Edge's extensions page.
2. Open Spotify and choose the **Spotifixer** button beside its Lyrics control.
   Spotify's native lyrics remain available independently.
3. To learn timestamps, start the prepared helper from PowerShell:

   ```powershell
   ./scripts/start-local-sync.ps1
   Get-Content local_sync/.state/helper-key.txt
   ```

4. Save that key in Spotifixer's toolbar popup and choose **Start local sync**.
   Restart the song at the beginning and let it finish uninterrupted. The panel
   explains when it is learning for the next listen. Pause/seek during recording
   invalidates that attempt; saved-cache playback supports both.
5. Replay after alignment finishes. Matching saved estimates load without starting
   recording. The extension retains up to 50 learned versions within a 2 MiB
   timestamp cache, so those versions replay even when the helper is off.
   Provider-timed songs skip learning.

The prepared learner uses standard Python, local FFmpeg and an extracted Kaldi CPU
runtime in WSL Ubuntu-24.04. Model/runtime files are ignored and are not included
in the small extension package. For setup, storage measurements, experimental
support checks and reproduction, see [local_sync/README.md](local_sync/README.md).
No audio is uploaded and no paid inference service is used. After learning, use
`./scripts/start-local-sync.ps1 -CacheOnly` to serve saved timings without models,
WSL or third-party Python packages. Stop the existing helper before switching.

```mermaid
flowchart LR
    P[Matching provider lyrics] -->|timestamps| H[Current line highlight]
    P -->|plain text| L[Plain lyrics on first listen]
    L -->|explicit tab capture| A[Local completed recording alignment]
    A --> C[Track and lyric version cache]
    C -->|later listen| H
```

## Local development

Load this folder with **Load unpacked** at `chrome://extensions` with Developer mode enabled.
After editing the scripts, reload the extension and refresh the Spotify tab. Open Spotify's
lyrics panel or the separate Spotifixer view to fetch lyrics.

The content script starts at `document_idle`, observes relevant DOM changes, and coalesces
updates instead of polling. Track-specific request state prevents stale results from rendering.
Successful lyrics (up to 50 tracks) and parsed artist catalogs (up to 20 artists) are cached
in memory for 30 minutes; caches reset when the tab reloads. The background worker shares
concurrent requests for the same URL, checks HTTP errors, and times requests out after 12 seconds.
Transient errors receive two automatic retries with backoff. Reopening the lyrics panel
allows another attempt after a failed lookup. Foreign page HTML is parsed separately, and
only lyric text is inserted into Spotify; the original placeholder is restored on cleanup.

## Tests

Requires Node.js and npm. Testing dependencies are only used for development;
the extension itself runs directly from `manifest.json` without a build step.

```powershell
npm ci
npx playwright install chromium
npm test
```

Tests use controlled Spotify/provider HTML fixtures to cover startup, retries, song-change
races, caching, DOM replacement, native lyrics, safe text rendering, and unrelated DOM traffic.
An integration test loads the unpacked extension in Chromium and exercises real extension
messaging with a mocked lyrics provider. These tests do not replace authenticated
Spotify checks or prove live provider availability; changes to site markup may require
updating the selectors or parsing logic.

## Lyric alignment experiments

The separate [streaming input lab](experiments/streaming-input/README.md) captures
short tab-audio samples and playback timing. The current
[local timestamp learner](local_sync/README.md) adds complete capture, alignment,
cache and highlighting tests. The lab's received-audio boundary still applies:
the extension cannot obtain future Spotify audio.

The [offline model comparison](experiments/lyrics-alignment/SINGING_MODEL_RESULTS.md)
records the earlier singing-alignment experiments and their limitations.



