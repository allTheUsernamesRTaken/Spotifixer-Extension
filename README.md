# Spotifixer-Extension
fixes spotify lyrics
--
I made this a while back in highschool but i didnt really get in the habit of uploading my projects 
so im gonna start that now, this basically just fetches spotify lyrics from lyrics.com and injects it
into the spotify DOM

## Local development

Load this folder with **Load unpacked** at `chrome://extensions` with Developer mode enabled.
After editing the scripts, reload the extension and refresh the Spotify tab. Open Spotify's
lyrics panel to fetch lyrics when Spotify's own lyrics are unavailable.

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

Tests use controlled Spotify/Lyrics.com HTML fixtures to cover startup, retries, song-change
races, caching, DOM replacement, native lyrics, safe text rendering, and unrelated DOM traffic.
An integration test loads the unpacked extension in Chromium and exercises real extension
messaging with a mocked lyrics provider. These tests do not verify the current authenticated
Spotify DOM or live Lyrics.com availability; changes to either site's markup may require
updating the selectors or parsing logic.

## Lyric alignment experiments

The separate [streaming input lab](experiments/streaming-input/README.md) captures
short tab-audio samples and playback timing to test the input path for future
online alignment. It includes a controlled real-capture integration test and
packet replay checks. It does not synchronize lyrics yet.

The [offline model comparison](experiments/lyrics-alignment/SINGING_MODEL_RESULTS.md)
records the earlier singing-alignment experiments and their limitations.



