"use strict";

const pendingPages = new Map();

function validateLyricsURL(value) {
  const url = new URL(value);
  if (url.origin !== "https://www.lyrics.com" || url.username || url.password
    || !/^\/(?:serp\.php$|artist\/[^/]+\/\d+\/?$|lyric(?:-lf)?\/\d+\/)/i.test(url.pathname)) {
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
        throw Object.assign(new Error(`Lyrics.com returned HTTP ${response.status}`), {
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
