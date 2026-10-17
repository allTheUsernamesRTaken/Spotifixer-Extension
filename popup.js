const status = document.querySelector("#sync-status");
const key = document.querySelector("#helper-key");
let busy = false;
let noticeUntil = 0;
const streaming = document.querySelector('#experimental-streaming');
function describeMode() {
  document.querySelector('#sync-mode-title').textContent = streaming.checked ? 'Live lyric sync' : 'Local timestamp learning';
  document.querySelector('#sync-mode-description').textContent = streaming.checked
    ? 'The experimental streaming helper estimates the current line while you listen. Uncertain lines stay unhighlighted. This mode does not save timestamps for later listens.'
    : 'Saved timings replay automatically, even when the helper is off. To learn a new song, run the local helper, start local sync here and play from the beginning without pausing or seeking. First listens show plain lyrics.';
}
streaming.addEventListener('change', describeMode);

async function refresh() {
  if (busy || Date.now() < noticeUntil) return;
  try {
    const response = await chrome.runtime.sendMessage({ type: "syncGetState" });
    const state = response?.state;
    status.textContent = response?.providerSynced && !response?.active ? "Synced lyrics are already available. Recording is off."
      : state?.status === "cached" && !response?.active ? "Estimated sync from your local timestamp cache. Recording is off."
      : response?.active ? state?.status === "cached" ? "Estimated sync from your local timestamp cache."
      : state?.status === "provider" ? "Provider timestamps are ready. Learning resumes on a song without them."
      : state?.mode === "first-listen experimental" ? "Live lyric sync · experimental. Uncertain lines stay unhighlighted."
      : state?.status === "queued" ? "Waiting to generate timestamps locally. You can keep listening."
      : state?.status === "aligning" ? "Generating timestamps locally. This may take a few minutes."
      : state?.reason || "Learning timestamps for a later listen. Keep this playthrough uninterrupted."
      : state?.reason || "Plain lyrics are ready. Local sync is off.";
    document.querySelector("#stop-sync").disabled = !response?.active;
    streaming.disabled = Boolean(response?.active);
    document.querySelector("#start-sync").disabled = Boolean(response?.active) || state?.status === "cached" || Boolean(response?.providerSynced);
  } catch { status.textContent = "Reload the extension to reconnect."; }
}

chrome.storage.local.get(["syncHelperKey", "syncExperimentalStreaming"]).then(settings => {
  key.value = settings.syncHelperKey || "";
  streaming.checked = settings.syncExperimentalStreaming === true;
  describeMode();
});
document.querySelector("#start-sync").addEventListener("click", async () => {
  if (busy) return;
  busy = true;
  try {
    const value = key.value.trim();
    if (value.length < 32 || value.length > 128) throw new Error("Enter the key from your local helper.");
    await chrome.storage.local.set({ syncHelperKey: value,
      syncExperimentalStreaming: streaming.checked });
    status.textContent = "Connecting to the local helper…";
    const result = await chrome.runtime.sendMessage({ type: "syncStart" });
    if (!result?.ok) throw new Error(result?.error || "Could not start local sync.");
  } catch (error) { status.textContent = error.message; noticeUntil = Date.now() + 10000; }
  finally { busy = false; await refresh(); }
});
document.querySelector("#stop-sync").addEventListener("click", async () => {
  busy = true;
  try { await chrome.runtime.sendMessage({ type: "syncStop" }); }
  catch { status.textContent = "Could not contact capture. Close the Spotify tab to release it."; }
  finally { busy = false; await refresh(); }
});
void refresh();
setInterval(refresh, 1500);
