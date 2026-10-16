(() => {
  "use strict";

  const LYRICS_ORIGIN = "https://www.lyrics.com";
  const CACHE_TTL = 30 * 60 * 1000;
  const RETRY_DELAYS = [2000, 5000];
  const BUTTON = '[data-testid="lyrics-button"]';
  const TITLE = '[data-testid="context-item-info-title"]';
  const ARTISTS = '[data-testid="context-item-info-subtitles"]';
  const TRACK_LINK = '[data-testid="now-playing-widget"] a[href*="/track/"]';
  const PANEL = 'div[style*="--lyrics-color-background"]';
  const NATIVE_LYRICS = '[data-testid="fullscreen-lyric"]';
  const OWN_UI = '[data-spotifixer], [data-spotifixer-control]';
  const WATCHED = [BUTTON, TITLE, ARTISTS, TRACK_LINK, PANEL, NATIVE_LYRICS].join(",");
  const lyricsCache = new Map();
  const artistCache = new Map();
  const pendingArtists = new Map();
  let currentTrack = null;
  let mounted = null;
  let scheduled = null;
  let wasOpen = false;
  let fallbackOpen = false;
  let fallback = null;
  let entrypoint = null;

  function normalize(text) {
    return text.normalize("NFKC").replace(/[‘’]/g, "'").replace(/\s+/g, " ").trim().toLowerCase();
  }

  function cached(cache, key) {
    const entry = cache.get(key);
    if (!entry) return null;
    if (Date.now() - entry.time >= CACHE_TTL) {
      cache.delete(key);
      return null;
    }
    return entry.value;
  }

  function remember(cache, key, value, limit) {
    cache.delete(key);
    cache.set(key, { value, time: Date.now() });
    if (cache.size > limit) cache.delete(cache.keys().next().value);
    return value;
  }

  function readTrack() {
    const titleNode = document.querySelector(TITLE) || document.querySelector(TRACK_LINK);
    const parts = document.title.split(/\s*•\s*/);
    const title = titleNode?.textContent.trim() || (parts.length > 1 ? parts[0] : "");
    const artist = document.querySelector(`${ARTISTS} a`)?.textContent.trim()
      || (parts.length > 1 ? parts[1] : "");
    if (!title || !artist) return null;
    // Current Spotify links the footer title to an album for some music videos.
    // Match the playback clock's href instead of silently dropping that identity.
    const link = titleNode?.matches('a[href]') ? titleNode : titleNode?.querySelector('a[href]');
    const maximum = Number(document.querySelector('[data-testid="playback-progressbar"] input[type="range"]')?.getAttribute("max"));
    return { title, artist, duration: maximum > 0 ? maximum / 1000 : null,
      key: JSON.stringify([link?.getAttribute("href") || "", title, artist]) };
  }

  function parseTimedLyrics(text, duration) {
    if (!text || text.length > 100000 || !Number.isFinite(duration)) return null;
    const offset = Number([...text.matchAll(/^\[offset:([+-]?\d+)\]\s*$/gim)].at(-1)?.[1] || 0) / 1000;
    const entries = [];
    for (const line of text.split(/\r?\n/)) {
      const tags = [...line.matchAll(/\[(\d{1,2}):([0-5]\d(?:\.\d{1,3})?)\]/g)];
      if (!tags.length) continue;
      const words = line.replace(/\[(\d{1,2}):([0-5]\d(?:\.\d{1,3})?)\]/g, "").trim();
      // LRC positive offsets bring the lyrics forward (earlier in playback).
      for (const tag of tags) entries.push({ start: Number(tag[1]) * 60 + Number(tag[2]) - offset, text: words });
    }
    if (!entries.length || entries.length > 2000 || entries.some(line => line.start < 0 || line.start > duration)) return null;
    entries.sort((a, b) => a.start - b.start);
    if (entries.some((line, index) => index && line.start === entries[index - 1].start)) return null;
    const timings = entries.flatMap((line, index) => {
      const end = entries[index + 1]?.start ?? duration;
      return line.text && end > line.start ? [{ ...line, end, enabled: true }] : [];
    });
    return timings.length ? timings : null;
  }

  async function loadStructuredLyrics(track) {
    if (!track.duration) return null;
    const response = await new Promise((resolve, reject) => {
      const timeout = setTimeout(() => reject(new Error("LRCLIB request timed out")), 15000);
      try {
        chrome.runtime.sendMessage({ type: "fetchLyricsRecord", track: {
          title: track.title, artist: track.artist, duration: track.duration,
        } }, reply => {
          clearTimeout(timeout);
          if (chrome.runtime.lastError) reject(new Error(chrome.runtime.lastError.message));
          else resolve(reply);
        });
      } catch (error) { clearTimeout(timeout); reject(error); }
    });
    const record = response?.success && response.record;
    if (!record) return null;
    const timings = parseTimedLyrics(record.syncedLyrics, track.duration);
    const lyrics = timings ? timings.map(line => line.text).join("\n") : record.plainLyrics?.trim();
    if (!lyrics) return null;
    return { lyrics, timings, source: "LRCLIB", sourceURL: "https://lrclib.net" };
  }

  function fetchPage(url) {
    return new Promise((resolve, reject) => {
      const timeout = setTimeout(() => reject(new Error("Lyrics request timed out")), 15000);
      try {
        chrome.runtime.sendMessage({ type: "fetchLyricsPage", url }, response => {
          clearTimeout(timeout);
          const runtimeError = chrome.runtime.lastError;
          if (runtimeError || !response?.success) {
            const error = new Error(runtimeError?.message || response?.error || "No response from extension");
            error.retryable = response?.retryable !== false;
            reject(error);
          } else {
            resolve(response.html);
          }
        });
      } catch (error) {
        clearTimeout(timeout);
        reject(error);
      }
    });
  }

  function lyricsURL(href) {
    try {
      const url = new URL(href, LYRICS_ORIGIN);
      return url.origin === LYRICS_ORIGIN && !url.username && !url.password ? url : null;
    } catch {
      return null;
    }
  }

  function decodePath(part) {
    try {
      return decodeURIComponent(part.replace(/\+/g, " "));
    } catch {
      return part;
    }
  }

  function notFound(message) {
    return Object.assign(new Error(message), { retryable: false });
  }

  async function loadArtist(artist) {
    const key = normalize(artist);
    const existing = cached(artistCache, key);
    if (existing) return existing;
    if (pendingArtists.has(key)) return pendingArtists.get(key);

    const request = (async () => {
      const searchURL = new URL("/serp.php", LYRICS_ORIGIN);
      searchURL.searchParams.set("st", artist);
      searchURL.searchParams.set("qtype", "2");
      const search = new DOMParser().parseFromString(await fetchPage(searchURL.href), "text/html");
      const artistSlug = normalize(artist.replace(/-/g, " "));
      const artistLink = Array.from(search.querySelectorAll("a[href]")).map(link => ({
        url: lyricsURL(link.getAttribute("href")),
        name: normalize(link.textContent),
      })).find(({ url, name }) => url && /^\/artist\/[^/]+\/\d+\/?$/i.test(url.pathname)
        && (name === key || normalize(decodePath(url.pathname.split("/")[2]).replace(/-/g, " ")) === artistSlug));
      if (!artistLink) throw notFound("Could not find the artist");

      const page = new DOMParser().parseFromString(await fetchPage(artistLink.url.href), "text/html");
      const songs = Array.from(page.querySelectorAll("a[href]")).flatMap(link => {
        const url = lyricsURL(link.getAttribute("href"));
        if (!url || !/^\/lyric(?:-lf)?\/\d+\//i.test(url.pathname)) return [];
        return [{
          url: url.href,
          title: normalize(link.textContent),
          pathTitle: normalize(decodePath(url.pathname.split("/").filter(Boolean).at(-1))),
        }];
      });
      if (!songs.length) throw notFound("Could not find songs on the artist page");
      return remember(artistCache, key, songs, 20);
    })();
    pendingArtists.set(key, request);
    try {
      return await request;
    } finally {
      pendingArtists.delete(key);
    }
  }

  function titleVariants(title) {
    // Preserve hyphens inside names; only strip separated version suffixes.
    const withoutSuffix = title.split(/\s+[-–—]\s+/)[0];
    return [...new Set([title, withoutSuffix,
      title.replace(/\s*\([^()]*\)\s*$/, ""),
      withoutSuffix.replace(/\s*\([^()]*\)\s*$/, ""),
    ].map(normalize).filter(Boolean))];
  }

  function plainText(body) {
    body.querySelectorAll("script, style, iframe, object, form, input, button").forEach(node => node.remove());
    body.querySelectorAll("br").forEach(node => node.replaceWith("\n"));
    return body.textContent.trim();
  }

  async function loadAZLyrics(track) {
    const slug = text => normalize(text).normalize("NFKD").replace(/[^a-z0-9]/g, "");
    // AZLyrics uses compact artist/song slugs. Keep requests bounded; exact
    // visible headings must still match, so a slug collision cannot supply lyrics.
    const artist = slug(track.artist.replace(/^the\s+/i, ""));
    const title = slug(titleVariants(track.title).at(-1));
    if (!artist || !title) throw notFound("No AZLyrics path for this track");
    const url = `https://www.azlyrics.com/lyrics/${artist}/${title}.html`;
    const page = new DOMParser().parseFromString(await fetchPage(url), "text/html");
    const heading = page.querySelector(".lyricsh");
    const artistName = heading?.querySelector("h2")?.textContent.replace(/\s+lyrics\s*$/i, "");
    const songName = page.querySelector("h1")?.textContent.replace(/\s+lyrics\s*$/i, "").replace(/^"|"$/g, "");
    if (!artistName || normalize(artistName) !== normalize(track.artist)
      || !titleVariants(track.title).includes(normalize(songName || ""))) throw notFound("AZLyrics page does not match this track");
    const comments = page.createTreeWalker(heading.parentElement, NodeFilter.SHOW_COMMENT);
    let body = null;
    while (comments.nextNode()) {
      if (/azlyrics\.com content.*third-party lyrics provider/i.test(comments.currentNode.textContent)) {
        body = comments.currentNode.parentElement;
        break;
      }
    }
    if (!body || body.tagName !== "DIV" || body.parentElement !== heading.parentElement) throw notFound("Could not find the AZLyrics lyric block");
    const lyrics = plainText(body);
    if (!lyrics || lyrics.length > 100000) throw notFound("AZLyrics returned no usable lyrics");
    return { lyrics, source: "AZLyrics", sourceURL: url, timings: null };
  }

  async function loadLyricsCom(track) {
    const songs = await loadArtist(track.artist);
    if (currentTrack !== track) return null;
    let song;
    for (const variant of titleVariants(track.title)) {
      song = songs.find(entry => entry.title === variant || entry.pathTitle === variant);
      if (song) break;
    }
    if (!song) throw notFound("Could not find the song");
    const page = new DOMParser().parseFromString(await fetchPage(song.url), "text/html");
    const body = page.querySelector("#lyric-body-text");
    if (!body) throw notFound("Could not find lyrics on the song page");
    const lyrics = plainText(body);
    if (!lyrics) throw notFound("The lyrics were empty");
    return { lyrics, source: "Lyrics.com", sourceURL: song.url, timings: null };
  }

  async function loadLyrics(track) {
    const existing = cached(lyricsCache, track.key);
    if (existing) { Object.assign(track, existing); return existing.lyrics; }
    const structured = await loadStructuredLyrics(track).catch(error => {
      console.warn("[Spotifixer] Structured lyrics unavailable:", error.message);
      return null;
    });
    if (currentTrack !== track) return null;
    if (structured) {
      Object.assign(track, structured);
      remember(lyricsCache, track.key, structured, 50);
      return structured.lyrics;
    }
    let result;
    try { result = await loadLyricsCom(track); }
    catch (primaryError) {
      if (currentTrack !== track) return null;
      try { result = await loadAZLyrics(track); }
      catch (fallbackError) {
        console.warn("[Spotifixer] AZLyrics unavailable:", fallbackError.message);
        throw primaryError;
      }
    }
    if (currentTrack !== track || !result) return null;
    Object.assign(track, result);
    remember(lyricsCache, track.key, result, 50);
    return result.lyrics;
  }

  function unmount() {
    if (!mounted) return;
    globalThis.SpotifixerSync?.detach?.(mounted.output);
    mounted.placeholder.hidden = mounted.wasHidden;
    mounted.output.remove();
    mounted.syncStatus.remove();
    mounted = null;
  }

  function clearRetry(track) {
    if (track?.retryTimer) clearTimeout(track.retryTimer);
    if (track) track.retryTimer = null;
  }

  function isOpen() {
    const button = document.querySelector(BUTTON);
    return fallbackOpen || button?.getAttribute("data-active") === "true" || button?.getAttribute("aria-pressed") === "true";
  }

  function closeFallback(restoreFocus = false) {
    fallbackOpen = false;
    fallback?.panel.remove();
    fallback = null;
    entrypoint?.setAttribute("aria-expanded", "false");
    if (restoreFocus) entrypoint?.focus();
    schedule();
  }

  function ensureEntrypoint(track) {
    const button = document.querySelector(BUTTON);
    // Keep the separate surface available for native plain/unsynced lyrics too.
    // Spotify's own panel remains the default until the listener chooses it.
    const needed = track && button;
    if (!needed) {
      entrypoint?.remove(); entrypoint = null;
      if (fallbackOpen) closeFallback();
      return;
    }
    if (!entrypoint?.isConnected || entrypoint.previousElementSibling !== button) {
      entrypoint?.remove();
      entrypoint = document.createElement("button");
      entrypoint.type = "button";
      entrypoint.dataset.spotifixerControl = "toggle";
      entrypoint.textContent = "Spotifixer";
      entrypoint.setAttribute("aria-label", "Show Spotifixer lyrics");
      entrypoint.setAttribute("aria-controls", "spotifixer-lyrics-panel");
      entrypoint.style.cssText = "background:#242424;color:#1ed760;border:1px solid #666;border-radius:16px;padding:6px 10px;cursor:pointer;font:600 12px system-ui;";
      entrypoint.addEventListener("click", () => {
        if (fallbackOpen) closeFallback();
        else { fallbackOpen = true; schedule(); }
      });
      button.after(entrypoint);
    }
    entrypoint.setAttribute("aria-expanded", String(fallbackOpen));
    if (!fallbackOpen) return;
    if (!fallback?.panel.isConnected) {
      const panel = document.createElement("aside");
      panel.id = "spotifixer-lyrics-panel";
      panel.dataset.spotifixerControl = "panel";
      panel.setAttribute("aria-label", "Spotifixer lyrics");
      panel.style.cssText = "position:fixed;z-index:100;top:80px;bottom:100px;right:16px;width:min(360px,calc(100vw - 32px));box-sizing:border-box;display:flex;flex-direction:column;background:#181818;color:#eee;border:1px solid #666;border-radius:12px;padding:20px;box-shadow:0 8px 32px #0009;font:16px/1.6 system-ui;";
      const heading = document.createElement("h2");
      heading.style.cssText = "margin:0 32px 0 0;font-size:20px;line-height:1.3;";
      const artist = document.createElement("p");
      artist.style.cssText = "margin:4px 0 16px;color:#b3b3b3;font-size:14px;";
      const close = document.createElement("button");
      close.type = "button";
      close.textContent = "×";
      close.setAttribute("aria-label", "Close Spotifixer lyrics");
      close.style.cssText = "position:absolute;right:12px;top:10px;background:transparent;color:white;border:0;font:28px system-ui;cursor:pointer;";
      close.addEventListener("click", () => closeFallback(true));
      panel.addEventListener("keydown", event => {
        if (event.key === "Escape") { event.stopPropagation(); closeFallback(true); }
      });
      const body = document.createElement("div");
      body.style.cssText = "overflow-y:auto;min-height:0;flex:1;overscroll-behavior:contain;";
      const placeholder = document.createElement("span");
      body.append(placeholder);
      const source = document.createElement("a");
      source.href = LYRICS_ORIGIN;
      source.target = "_blank"; source.rel = "noopener noreferrer";
      source.textContent = "Lyrics from Lyrics.com";
      source.style.cssText = "color:#b3b3b3;font-size:12px;margin-top:12px;";
      panel.append(heading, artist, close, body, source);
      document.body.append(panel);
      fallback = { panel, heading, artist, placeholder, close, source };
      close.focus();
    }
    if (fallback.heading.textContent !== track.title) fallback.heading.textContent = track.title;
    if (fallback.artist.textContent !== track.artist) fallback.artist.textContent = track.artist;
    const attribution = `${track.timings ? "Synced lyrics" : "Lyrics"} from ${track.source || "Lyrics.com"}`;
    if (fallback.source.textContent !== attribution) fallback.source.textContent = attribution;
    if (fallback.source.getAttribute("href") !== (track.sourceURL || LYRICS_ORIGIN)) fallback.source.href = track.sourceURL || LYRICS_ORIGIN;
  }

  function findPlaceholder() {
    if (fallbackOpen) return fallback?.placeholder || null;
    if (document.querySelector(NATIVE_LYRICS)) return null;
    for (const panel of document.querySelectorAll(PANEL)) {
      const placeholder = Array.from(panel.querySelectorAll("span")).find(span =>
        !span.closest(`${OWN_UI}, button, a`) && span.textContent.trim());
      if (placeholder) return placeholder;
    }
    return null;
  }

  function render(track, placeholder) {
    if (mounted && (!mounted.output.isConnected || mounted.placeholder !== placeholder || mounted.key !== track.key)) {
      unmount();
    }
    if (!mounted) {
      const output = document.createElement("div");
      output.setAttribute("data-spotifixer", "lyrics");
      output.setAttribute("role", "status");
      output.style.cssText = `white-space:pre-wrap;font-size:${fallbackOpen ? "18px" : "0.5em"};color:#eee;font-weight:normal;`;
      const syncStatus = document.createElement("p");
      syncStatus.dataset.spotifixerControl = "sync-status";
      syncStatus.setAttribute("role", "status");
      syncStatus.style.cssText = "font:12px/1.5 system-ui;color:#b3b3b3;margin:0 0 12px;";
      syncStatus.hidden = true;
      mounted = { output, syncStatus, placeholder, key: track.key, wasHidden: placeholder.hidden, status: null };
      placeholder.hidden = true;
      if (fallbackOpen) fallback.source.before(syncStatus);
      else placeholder.before(syncStatus);
      placeholder.before(output);
    }
    if (mounted.status === track.status) return;
    mounted.status = track.status;
    mounted.output.textContent = track.status === "ready" ? track.lyrics
      : track.status === "failed" ? `Lyrics unavailable for ${track.title} by ${track.artist}.`
      : track.status === "retrying" ? "Couldn't load lyrics. Retrying…"
      : "Fetching lyrics…";
    if (track.status === "ready") globalThis.SpotifixerSync?.attach(track, mounted.output, mounted.syncStatus);
  }

  async function requestLyrics(track) {
    track.status = "loading";
    try {
      const lyrics = await loadLyrics(track);
      if (currentTrack !== track || !lyrics) return;
      track.lyrics = lyrics;
      track.status = "ready";
    } catch (error) {
      if (currentTrack !== track) return;
      console.warn("[Spotifixer] Lyrics unavailable:", error.message);
      const delay = RETRY_DELAYS[track.attempts++];
      if (error.retryable !== false && delay !== undefined && isOpen()) {
        track.status = "retrying";
        track.retryTimer = setTimeout(() => {
          track.retryTimer = null;
          if (currentTrack !== track) return;
          track.status = "idle";
          schedule();
        }, delay);
      } else {
        track.status = "failed";
      }
    }
    schedule();
  }

  function reconcile() {
    scheduled = null;
    const metadata = readTrack();
    globalThis.SpotifixerSync?.observeTrack?.(metadata);
    if (metadata?.key !== currentTrack?.key) {
      clearRetry(currentTrack);
      currentTrack = metadata ? { ...metadata, status: "idle", attempts: 0 } : null;
      unmount();
    }
    if (metadata && currentTrack) currentTrack.duration = metadata.duration;
    ensureEntrypoint(currentTrack);
    const open = isOpen();
    const reopened = open && !wasOpen;
    wasOpen = open;
    if (!open || !currentTrack) {
      clearRetry(currentTrack);
      if (currentTrack?.status === "retrying") currentTrack.status = "failed";
      unmount();
      return;
    }
    // Spotify can replace its placeholder while a request is in flight.
    if (mounted && (!mounted.placeholder.isConnected || !mounted.output.isConnected)) unmount();
    const placeholder = findPlaceholder();
    if (!placeholder) {
      clearRetry(currentTrack);
      if (currentTrack.status === "retrying") currentTrack.status = "idle";
      unmount();
      return;
    }
    if (reopened && currentTrack.status === "failed") {
      currentTrack.status = "idle";
      currentTrack.attempts = 0;
    }
    if (currentTrack.status === "idle") void requestLyrics(currentTrack);
    render(currentTrack, placeholder);
  }

  function schedule() {
    // Coalesce bursts without postponing work indefinitely on a busy page.
    if (scheduled === null) scheduled = setTimeout(reconcile, 100);
  }

  function relevantMutation(mutation) {
    const target = mutation.target.nodeType === Node.ELEMENT_NODE ? mutation.target : mutation.target.parentElement;
    if (target?.closest(OWN_UI)) return false;
    if (target?.closest(WATCHED)) return true;
    return [...mutation.addedNodes, ...mutation.removedNodes].some(node =>
      node.nodeType === Node.ELEMENT_NODE && !node.matches(OWN_UI)
      && (node.matches(WATCHED) || node.querySelector(WATCHED)));
  }

  function start() {
    new MutationObserver(mutations => {
      if (mutations.some(relevantMutation)) schedule();
    }).observe(document.body, {
      childList: true, subtree: true, characterData: true,
      attributes: true, attributeFilter: ["data-active", "aria-pressed", "href", "disabled", "aria-disabled"],
    });
    new MutationObserver(mutations => {
      if (mutations.some(mutation => mutation.target.nodeName === "TITLE"
        || mutation.target.parentElement?.nodeName === "TITLE"
        || [...mutation.addedNodes, ...mutation.removedNodes].some(node => node.nodeName === "TITLE"))) schedule();
    }).observe(document.head, { childList: true, subtree: true, characterData: true });
    schedule();
  }

  if (document.body) start();
  else document.addEventListener("DOMContentLoaded", start, { once: true });
})();
