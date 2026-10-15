"use strict";

importScripts("playback-clock.js");

let starting = false;
const offscreenURL = chrome.runtime.getURL("offscreen.html");

function supported(url) {
  const parsed = new URL(url);
  return parsed.origin === "https://open.spotify.com"
    || (parsed.protocol === "http:" && parsed.hostname === "127.0.0.1");
}

async function ensureOffscreen() {
  const contexts = await chrome.runtime.getContexts({ contextTypes: ["OFFSCREEN_DOCUMENT"], documentUrls: [offscreenURL] });
  if (!contexts.length) {
    await chrome.offscreen.createDocument({ url: "offscreen.html", reasons: ["USER_MEDIA"],
      justification: "Capture tab audio after an explicit extension action and measure local PCM chunks." });
  }
}

async function start(tab) {
  if (starting) throw new Error("A capture is already starting.");
  starting = true;
  try {
    if (!supported(tab.url)) throw new Error("Use a Spotify tab or the local replay player.");
    await chrome.storage.local.remove("captureError");
    await ensureOffscreen();
    const current = await chrome.runtime.sendMessage({ target: "offscreen", type: "status" });
    if (current?.active) throw new Error("Stop the existing capture before starting another.");
    const streamId = await chrome.tabCapture.getMediaStreamId({ targetTabId: tab.id });
    const result = await chrome.runtime.sendMessage({ target: "offscreen", type: "start", streamId,
      tab: { id: tab.id, url: tab.url, title: tab.title }, maxSeconds: 30 });
    if (!result?.ok) throw new Error(result?.error || "Offscreen capture did not start.");
    return result;
  } finally {
    starting = false;
  }
}

chrome.action.onClicked.addListener(async tab => {
  try {
    await start(tab);
  } catch (error) {
    await chrome.storage.local.set({ captureError: error.message });
  }
  await chrome.tabs.create({ url: chrome.runtime.getURL("lab.html") });
});

chrome.runtime.onMessage.addListener((message, sender, reply) => {
  if (message?.target !== "background") return;
  if (sender.id !== chrome.runtime.id || !sender.url?.startsWith(chrome.runtime.getURL(""))) {
    reply({ ok: false, error: "Capture commands require an extension page." });
    return;
  }
  (async () => {
    if (message.type === "stop") return await chrome.runtime.sendMessage({ target: "offscreen", type: "stop" });
    if (message.type === "progress" && sender.url === offscreenURL) {
      await chrome.storage.local.set({ capture: message.summary });
      return { ok: true };
    }
    if (message.type === "snapshot" && sender.url === offscreenURL) {
      const results = await chrome.scripting.executeScript({ target: { tabId: message.tabId }, func: playbackSnapshot });
      return { ok: true, snapshot: results[0]?.result };
    }
    throw new Error("Unknown capture command.");
  })().then(reply, error => reply({ ok: false, error: error.message }));
  return true;
});
