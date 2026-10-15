"use strict";

if (typeof importScripts === "function") importScripts("sync-background.js");

const pendingPages = new Map();
const pendingRecords = new Map();
let providerRetryAfter = 0;
let providerCooldownLoaded = false;
let providerQueue = Promise.resolve();
let providerNextRequestAt = 0;

function normalizeMetadata(text) {
  return text.normalize("NFKC").replace(/[‘’]/g, "'").replace(/\s+/g, " ").trim().toLowerCase();
}

async function fetchLyricsRecord(track) {
  if (!track || typeof track.title !== "string" || typeof track.artist !== "string"
    || !track.title.trim() || !track.artist.trim() || track.title.length > 300 || track.artist.length > 300
    || !Number.isFinite(track.duration) || track.duration < 1 || track.duration > 3600) {
    throw Object.assign(new Error("Incomplete track metadata"), { retryable: false });
  }
  const url = new URL("https://lrclib.net/api/get");
  url.searchParams.set("track_name", track.title);
  url.searchParams.set("artist_name", track.artist);
  url.searchParams.set("duration", String(Math.round(track.duration)));
  if (pendingRecords.has(url.href)) return pendingRecords.get(url.href);
  if (pendingRecords.size >= 4) throw Object.assign(new Error("Lyrics provider is busy"), { retryable: false });
  const request = providerQueue.then(async () => {
    if (!providerCooldownLoaded) {
      const saved = await chrome.storage?.local.get("lrclibRetryAfter");
      providerRetryAfter = Math.max(providerRetryAfter, Number(saved?.lrclibRetryAfter) || 0);
      providerCooldownLoaded = true;
    }
    if (Date.now() < providerRetryAfter) throw Object.assign(new Error("LRCLIB is cooling down after a rate limit"), { retryable: false });
    const spacing = providerNextRequestAt - Date.now();
    if (spacing > 0) await new Promise(resolve => setTimeout(resolve, spacing));
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 12000);
    try {
      const response = await fetch(url.href, { signal: controller.signal, credentials: "omit", redirect: "error",
        headers: { "Lrclib-Client": `Spotifixer/${chrome.runtime.getManifest?.().version || "dev"} (https://github.com/allTheUsernamesRTaken/Spotifixer-Extension)` } });
      if (response.status === 404) return null;
      if (response.status === 429 || response.status === 503) {
        const header = response.headers.get("Retry-After");
        const seconds = header && /^\d+$/.test(header) ? Number(header) : null;
        const until = seconds !== null ? Date.now() + seconds * 1000 : Date.parse(header || "");
        providerRetryAfter = Math.max(Date.now() + 60000, Number.isFinite(until) ? until : 0);
        await chrome.storage?.local.set({ lrclibRetryAfter: providerRetryAfter });
        throw Object.assign(new Error(`LRCLIB returned HTTP ${response.status}`), { retryable: false });
      }
      if (!response.ok) throw new Error(`LRCLIB returned HTTP ${response.status}`);
      if (!/^application\/json\b/i.test(response.headers.get("Content-Type") || "")) throw new Error("LRCLIB returned an unexpected response");
      const text = await response.text();
      if (text.length > 200000) throw new Error("Lyrics record is too large");
      const record = JSON.parse(text);
      if (typeof record.trackName !== "string" || typeof record.artistName !== "string"
        || normalizeMetadata(record.trackName) !== normalizeMetadata(track.title)
        || normalizeMetadata(record.artistName) !== normalizeMetadata(track.artist)
        || !Number.isFinite(record.duration) || Math.abs(record.duration - track.duration) > 2) return null;
      return { id: Number.isSafeInteger(record.id) ? record.id : null,
        plainLyrics: typeof record.plainLyrics === "string" ? record.plainLyrics : null,
        syncedLyrics: typeof record.syncedLyrics === "string" ? record.syncedLyrics : null };
    } finally { clearTimeout(timeout); providerNextRequestAt = Date.now() + 250; }
  });
  providerQueue = request.catch(() => {});
  pendingRecords.set(url.href, request);
  try { return await request; } finally { pendingRecords.delete(url.href); }
}

function validateLyricsURL(value) {
  const url = new URL(value);
  const lyricsCom = url.origin === "https://www.lyrics.com"
    && /^\/(?:serp\.php$|artist\/[^/]+\/\d+\/?$|lyric(?:-lf)?\/\d+\/)/i.test(url.pathname);
  const azLyrics = url.origin === "https://www.azlyrics.com"
    && /^\/lyrics\/[a-z0-9]+\/[a-z0-9]+\.html$/.test(url.pathname) && !url.search;
  if ((!lyricsCom && !azLyrics) || url.username || url.password) {
    throw Object.assign(new Error("Unsupported lyrics URL"), { retryable: false });
  }
  url.hash = "";
  return url.href;
}

async function fetchLyricsPage(url) {
  // Cache parsed results in the content script, not arbitrary HTTP 200 pages:
  // a temporary error page must not poison subsequent retry attempts.
  if (pendingPages.has(url)) return pendingPages.get(url);

  const request = (async () => {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 12000);
    try {
      const response = await fetch(url, { signal: controller.signal, credentials: "omit" });
      if (!response.ok) {
        const provider = new URL(url).hostname === "www.lyrics.com" ? "Lyrics.com" : "AZLyrics";
        throw Object.assign(new Error(`${provider} returned HTTP ${response.status}`), {
          retryable: response.status === 429 || response.status >= 500,
        });
      }
      validateLyricsURL(response.url || url);
      return await response.text();
    } finally {
      clearTimeout(timeout);
    }
  })();
  pendingPages.set(url, request);
  try {
    return await request;
  } finally {
    pendingPages.delete(url);
  }
}

chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
  if (request?.type === "fetchLyricsRecord") {
    try {
      if (sender.id !== chrome.runtime.id || new URL(sender.url).origin !== "https://open.spotify.com") throw new Error("Unsupported message sender");
    } catch (error) { sendResponse({ success: false, error: error.message, retryable: false }); return; }
    fetchLyricsRecord(request.track).then(record => sendResponse({ success: true, record }),
      error => sendResponse({ success: false, error: error.message, retryable: false }));
    return true;
  }
  if (request?.type !== "fetchLyricsPage") return;
  let url;
  try {
    if (sender.id !== chrome.runtime.id || new URL(sender.url).origin !== "https://open.spotify.com") {
      throw Object.assign(new Error("Unsupported message sender"), { retryable: false });
    }
    url = validateLyricsURL(request.url);
  } catch (error) {
    sendResponse({ success: false, error: error.message, retryable: false });
    return;
  }

  fetchLyricsPage(url).then(
    html => sendResponse({ success: true, html }),
    error => sendResponse({
      success: false,
      error: error.name === "AbortError" ? "Lyrics request timed out" : error.message,
      retryable: error.retryable !== false,
    }),
  );
  return true;
});
