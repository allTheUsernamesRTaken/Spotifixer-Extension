import { readCapture, wavBytes } from "./store.mjs";
const $ = id => document.getElementById(id);
let capture;
let refreshVersion = 0;
function save(bytes, name, type) {
  const url = URL.createObjectURL(new Blob([bytes], { type }));
  const link = document.createElement("a");
  link.href = url; link.download = name; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
async function refresh() {
  const version = ++refreshVersion;
  const { capture: summary, captureError } = await chrome.storage.local.get(["capture", "captureError"]);
  const saved = summary?.status !== "recording" ? await readCapture() : null;
  if (version !== refreshVersion) return;
  $("status").textContent = captureError || (summary?.status === "recording" ? "Recording tab audio…"
    : summary?.status === "error" ? "Recording stopped with an error" : summary ? "Recording complete" : "No capture yet");
  const seconds = summary?.durationSeconds ?? (summary?.recordedSamples || 0) / 16000;
  $("detail").textContent = !summary ? "" : summary.status === "recording"
    ? `${seconds.toFixed(1)} / ${summary.maxSeconds} seconds captured. Recording stops automatically.`
    : summary.status === "error" ? summary.error || "The capture could not be completed."
    : `${seconds.toFixed(1)} seconds saved. ${summary.audioDetected ? "Audio detected." : "The capture contained silence."} Recording has stopped; this results page stays open and Spotify keeps playing.`;
  $("summary").textContent = summary ? JSON.stringify(summary, null, 2) : "";
  $("stop").disabled = summary?.status !== "recording";
  capture = saved;
  $("wav").disabled = !capture?.chunks?.length;
  $("json").disabled = !capture;
  $("snapshots").textContent = capture ? JSON.stringify(capture.snapshots, null, 2) : "No playback timestamps received.";
}
$("stop").onclick = () => chrome.runtime.sendMessage({ target: "background", type: "stop" });
$("wav").onclick = () => save(wavBytes(capture.chunks), "spotifixer-capture.wav", "audio/wav");
$("json").onclick = () => save(JSON.stringify({ ...capture, chunks: capture.chunks.map(({ pcm, ...metadata }) => metadata) }, null, 2), "spotifixer-capture.json", "application/json");
chrome.storage.onChanged.addListener(() => { void refresh(); });
void refresh();
