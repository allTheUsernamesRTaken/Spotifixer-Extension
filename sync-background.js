(() => {
  "use strict";
  const offscreenURL = chrome.runtime.getURL("sync-offscreen.html");
  const popupURL = chrome.runtime.getURL("popup.html");
  let activeTab = null;
  let starting = false;
  let latest = null;
  let captureToken = null;
  const cachedTabs = new Map();
  const TIMING_CACHE = "syncTimingCacheV1";
  const MAX_TIMING_BYTES = 2 * 1024 * 1024;
  let timingWrites = Promise.resolve();

  function validTimings(state, track, lines) {
    if (!track || typeof track.key !== "string" || !track.key.length || track.key.length > 512
      || !Number.isFinite(track.duration) || track.duration < 1 || track.duration > 1200
      || !Array.isArray(lines) || !lines.length || lines.length > 500
      || lines.some(line => typeof line !== "string" || !line.length || line.length > 500)) return false;
    if (state?.status !== "cached" || state.track_key !== track.key || !Array.isArray(state.timings)
      || state.timings.length !== lines.length) return false;
    let previous = -1;
    return state.timings.every((line, index) => {
      if (!line || line.text !== lines[index]) return false;
      if (line.enabled === false && line.start === null && line.end === null) return true;
      if (!Number.isFinite(line.start) || !Number.isFinite(line.end) || line.start < previous
        || line.start < 0 || line.start >= line.end || line.end > track.duration + .05
        || (line.enabled !== undefined && typeof line.enabled !== "boolean")) return false;
      previous = line.start;
      return true;
    });
  }

  async function timingID(track, lines) {
    const bytes = new TextEncoder().encode(JSON.stringify([track.key, lines]));
    const hash = await crypto.subtle.digest("SHA-256", bytes);
    return Array.from(new Uint8Array(hash), value => value.toString(16).padStart(2, "0")).join("");
  }

  async function timingEntries() {
    const value = (await chrome.storage.local.get(TIMING_CACHE))[TIMING_CACHE];
    if (value?.schema !== 1 || !Array.isArray(value.entries) || value.entries.length > 50
      || new TextEncoder().encode(JSON.stringify(value)).length > MAX_TIMING_BYTES) return [];
    return value.entries.filter(entry => entry && typeof entry.id === "string" && /^[a-f0-9]{64}$/.test(entry.id));
  }

  async function savedTiming(track, lines) {
    await timingWrites;
    const id = await timingID(track, lines);
    const entry = (await timingEntries()).find(entry => entry.id === id && Number.isFinite(entry.duration)
      && Math.abs(entry.duration - track.duration) <= .1 + 1e-8 && validTimings(entry.state, track, lines));
    return entry?.state || null;
  }

  function saveTiming(track, lines, state) {
    if (!validTimings(state, track, lines)) return Promise.resolve();
    const task = timingWrites.then(async () => {
      const id = await timingID(track, lines);
      // Persist timestamps/text only. Never copy session IDs, helper keys,
      // recording paths or other transport fields into extension storage.
      const clean = { status: "cached", track_key: track.key, duration_seconds: track.duration,
        model_profile: typeof state.model_profile === "string" ? state.model_profile.slice(0, 128) : "NUS structural support checks",
        timings: state.timings.map(line => ({ text: line.text, start: line.start, end: line.end, enabled: line.enabled !== false })) };
      const entries = [...(await timingEntries()).filter(entry => entry.id !== id), { id, duration: track.duration, state: clean }];
      const value = { schema: 1, entries };
      while (entries.length > 50 || new TextEncoder().encode(JSON.stringify(value)).length > MAX_TIMING_BYTES) entries.shift();
      await chrome.storage.local.set({ [TIMING_CACHE]: value });
    });
    // A quota/storage failure must not invalidate a successful helper result.
    timingWrites = task.catch(() => {});
    return timingWrites;
  }

  function spotify(sender) {
    try { return sender.id === chrome.runtime.id && new URL(sender.url).origin === "https://open.spotify.com"; }
    catch { return false; }
  }

  async function lookupCache(message, sender) {
    const { track, lines } = message;
    if (!Number.isInteger(sender.tab?.id) || !track || typeof track.key !== "string" || !track.key.length || track.key.length > 512
      || !Number.isFinite(track.duration) || track.duration < 1 || track.duration > 1200
      || !Array.isArray(lines) || !lines.length || lines.length > 500
      || lines.some(line => typeof line !== "string" || !line.length || line.length > 500)) throw new Error("Invalid cache lookup.");
    const tabId = sender.tab.id;
    cachedTabs.get(tabId)?.controller?.abort();
    const entry = { controller: new AbortController(), state: null };
    cachedTabs.set(tabId, entry);
    if (cachedTabs.size > 32) {
      const oldest = cachedTabs.keys().next().value;
      cachedTabs.get(oldest)?.controller?.abort(); cachedTabs.delete(oldest);
    }
    const timer = setTimeout(() => entry.controller.abort(), 2000);
    try {
      const saved = await savedTiming(track, lines).catch(() => null);
      if (saved) {
        if (cachedTabs.get(tabId) === entry) entry.state = saved;
        return { state: saved };
      }
      const settings = await chrome.storage.local.get("syncHelperKey");
      if (typeof settings.syncHelperKey !== "string" || settings.syncHelperKey.length < 32) return { state: null };
      const response = await fetch("http://127.0.0.1:43128/cache", { method: "POST", credentials: "omit",
        headers: { "Content-Type": "application/json", "X-Spotifixer-Key": settings.syncHelperKey },
        body: JSON.stringify({ track, lines }), signal: entry.controller.signal });
      if (!response.ok) return { state: null };
      const state = await response.json();
      if (!validTimings(state, track, lines)) return { state: null };
      if (cachedTabs.get(tabId) === entry) entry.state = state;
      await saveTiming(track, lines, state);
      return { state };
    } catch { return { state: null }; }
    finally { clearTimeout(timer); }
  }

  async function ensureOffscreen() {
    const contexts = await chrome.runtime.getContexts({ contextTypes: ["OFFSCREEN_DOCUMENT"] });
    if (contexts.some(context => context.documentUrl !== offscreenURL)) throw new Error("Another extension audio document is active.");
    if (contexts.length) await chrome.offscreen.closeDocument();
    await chrome.offscreen.createDocument({ url: "sync-offscreen.html", reasons: ["USER_MEDIA"],
      justification: "Capture the explicitly selected Spotify tab for local lyric syncing." });
    for (let attempt = 0; attempt < 10; attempt++) {
      const status = await chrome.runtime.sendMessage({ type: "syncOffscreenStatus" }).catch(() => null);
      if (status?.ready) return;
      await new Promise(resolve => setTimeout(resolve, 50));
    }
    throw new Error("Local audio capture document did not become ready.");
  }

  chrome.runtime.onMessage.addListener((message, sender, reply) => {
    if (!message?.type?.startsWith("sync")) return;
    (async () => {
      if (message.type === "syncGetState" && (spotify(sender) || (sender.id === chrome.runtime.id && sender.url === popupURL))) {
        if (spotify(sender)) return { state: sender.tab?.id === activeTab ? latest : cachedTabs.get(sender.tab?.id)?.state || null,
          active: sender.tab?.id === activeTab };
        const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
        if (activeTab !== null) return { state: latest, active: true };
        const state = cachedTabs.get(tab?.id)?.state;
        const snapshot = tab?.id ? await chrome.tabs.sendMessage(tab.id, { type: "syncSnapshot", availabilityOnly: true }).catch(() => null) : null;
        return { state: state && snapshot?.track?.key === state.track_key ? state : null, active: false,
          ...(snapshot?.providerTimings ? { providerSynced: true } : {}) };
      }
      if (message.type === "syncLookupCache" && spotify(sender)) return lookupCache(message, sender);
      if (message.type === "syncStart" && sender.id === chrome.runtime.id && sender.url === popupURL) {
        if (starting || activeTab !== null) throw new Error("Stop the active local sync session first.");
        starting = true;
        try {
          const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
          if (!tab?.url?.startsWith("https://open.spotify.com/")) throw new Error("Open the Spotify web player first.");
          const settings = await chrome.storage.local.get(["syncHelperKey", "syncExperimentalStreaming"]);
          if (!settings.syncHelperKey) throw new Error("Enter the key from the local helper first.");
          const snapshot = await chrome.tabs.sendMessage(tab.id, { type: "syncSnapshot" });
          if (!snapshot?.track || !snapshot.lines?.length || !snapshot.track.duration) throw new Error("Open the lyrics panel or Spotifixer button and wait for lyrics to load.");
          if (snapshot.providerTimings) return { ok: true, providerSynced: true };
          await ensureOffscreen();
          const streamId = await chrome.tabCapture.getMediaStreamId({ targetTabId: tab.id });
          activeTab = tab.id;
          captureToken = crypto.randomUUID();
          let timeout;
          const result = await Promise.race([
            chrome.runtime.sendMessage({ type: "syncOffscreenStart", streamId, key: settings.syncHelperKey, snapshot, captureToken,
              streaming: settings.syncExperimentalStreaming === true }),
            new Promise((_, reject) => { timeout = setTimeout(() => reject(new Error("Local audio capture startup timed out.")), 15000); }),
          ]).finally(() => clearTimeout(timeout));
          if (!result?.ok) throw new Error(result?.error || "Local capture did not start.");
          return { ok: true };
        } catch (error) {
          activeTab = null; captureToken = null;
          await chrome.offscreen.closeDocument().catch(() => {});
          throw error;
        }
        finally { starting = false; }
      }
      if (message.type === "syncStop" && sender.id === chrome.runtime.id && sender.url === popupURL) {
        const stoppedTab = activeTab;
        const result = await chrome.runtime.sendMessage({ type: "syncOffscreenStop" });
        if (stoppedTab !== null) await chrome.tabs.sendMessage(stoppedTab, { type: "syncState", state: null }).catch(() => {});
        cachedTabs.get(stoppedTab)?.controller?.abort(); cachedTabs.delete(stoppedTab);
        activeTab = null; latest = null; captureToken = null;
        return result;
      }
      if (sender.id === chrome.runtime.id && sender.url === offscreenURL) {
        if (message.captureToken !== captureToken) return { ok: false, error: "Obsolete capture" };
        if (message.type === "syncClock") {
          if (activeTab === null) throw new Error("Capture tab is no longer active.");
          return await chrome.tabs.sendMessage(activeTab, { type: "syncSnapshot" });
        }
        if (message.type === "syncProgress") {
          latest = message.state;
          if (latest?.status === "cached" && Number.isFinite(latest.duration_seconds)) {
            const lines = latest.timings?.map(line => line?.text);
            if (Array.isArray(lines) && lines.length && lines.every(line => typeof line === "string")) {
              await saveTiming({ key: latest.track_key, duration: latest.duration_seconds }, lines, latest);
            }
          }
          if (activeTab !== null) await chrome.tabs.sendMessage(activeTab, { type: "syncState", state: latest }).catch(() => {});
          if (message.stopped) { activeTab = null; captureToken = null; }
          return { ok: true };
        }
      }
      throw new Error("Unsupported sync command.");
    })().then(reply, error => reply({ ok: false, error: error.message }));
    return true;
  });
  chrome.tabs.onRemoved.addListener(tabId => {
    cachedTabs.get(tabId)?.controller?.abort(); cachedTabs.delete(tabId);
    if (tabId === activeTab) {
      activeTab = null; latest = null; captureToken = null;
      void chrome.runtime.sendMessage({ type: "syncOffscreenStop" }).catch(() => {});
    }
  });
})();
