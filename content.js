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
  const OWN_UI = '[data-spotifixer]';
  const WATCHED = [BUTTON, TITLE, ARTISTS, TRACK_LINK, PANEL, NATIVE_LYRICS].join(",");
  const lyricsCache = new Map();
  const artistCache = new Map();
  const pendingArtists = new Map();
  let currentTrack = null;
  let mounted = null;
  let scheduled = null;
  let wasOpen = false;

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
    const link = titleNode?.matches('a[href*="/track/"]') ? titleNode
      : titleNode?.querySelector('a[href*="/track/"]');
    return { title, artist, key: JSON.stringify([link?.getAttribute("href") || "", title, artist]) };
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

  async function loadLyrics(track) {
    const existing = cached(lyricsCache, track.key);
    if (existing) return existing;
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
    body.querySelectorAll("script, style, iframe, object").forEach(node => node.remove());
    body.querySelectorAll("br").forEach(node => node.replaceWith("\n"));
    const lyrics = body.textContent.trim();
    if (!lyrics) throw notFound("The lyrics were empty");
    return remember(lyricsCache, track.key, lyrics, 50);
  }

  function unmount() {
    if (!mounted) return;
    mounted.placeholder.hidden = mounted.wasHidden;
    mounted.output.remove();
    mounted = null;
  }

  function clearRetry(track) {
    if (track?.retryTimer) clearTimeout(track.retryTimer);
    if (track) track.retryTimer = null;
  }

  function isOpen() {
    const button = document.querySelector(BUTTON);
    return button?.getAttribute("data-active") === "true" || button?.getAttribute("aria-pressed") === "true";
  }

  function findPlaceholder() {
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
      output.style.cssText = "white-space:pre-wrap;font-size:0.5em;color:#eee;font-weight:normal;";
      mounted = { output, placeholder, key: track.key, wasHidden: placeholder.hidden, status: null };
      placeholder.hidden = true;
      placeholder.before(output);
    }
    if (mounted.status === track.status) return;
    mounted.status = track.status;
    mounted.output.textContent = track.status === "ready" ? track.lyrics
      : track.status === "failed" ? `Lyrics unavailable for ${track.title} by ${track.artist}.`
      : track.status === "retrying" ? "Couldn't load lyrics. Retrying…"
      : "Fetching lyrics…";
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
    if (metadata?.key !== currentTrack?.key) {
      clearRetry(currentTrack);
      currentTrack = metadata ? { ...metadata, status: "idle", attempts: 0 } : null;
      unmount();
    }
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
      attributes: true, attributeFilter: ["data-active", "aria-pressed", "href"],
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
