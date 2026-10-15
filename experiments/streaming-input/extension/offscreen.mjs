import { saveCapture } from "./store.mjs";

let session = null;
let busy = false;
let publication = Promise.resolve();

function publish() {
  if (!session) return Promise.resolve();
  const { chunks, snapshots, ...summary } = session.report;
  const message = { target: "background", type: "progress",
    summary: { ...summary, recordedSamples: chunks.at(-1)?.endSample || 0,
      chunks: chunks.length, snapshots: snapshots.length } };
  // A slow recording update must not overwrite the final completed state.
  publication = publication.catch(() => {}).then(() => chrome.runtime.sendMessage(message));
  return publication;
}

async function finish(error = null) {
  const active = session;
  if (!active || active.finishing) return;
  active.finishing = true;
  clearInterval(active.clock);
  clearTimeout(active.watchdog);
  active.stream.getTracks().forEach(track => track.stop());
  active.node?.disconnect();
  active.source?.disconnect();
  await active.context.close();
  active.report.status = error ? "error" : "complete";
  active.report.error = error;
  active.report.finishedWallMs = Date.now();
  const frames = active.report.chunks.reduce((sum, chunk) => sum + chunk.endSample - chunk.startSample, 0);
  active.report.durationSeconds = frames / 16000;
  active.report.audioDetected = active.report.chunks.some(chunk => chunk.rms > 0.0001);
  try {
    await saveCapture(active.report);
  } catch (storageError) {
    active.report.status = "error";
    active.report.error = `Could not save capture: ${storageError.message}`;
  }
  try { await publish(); }
  finally { if (session === active) session = null; }
}

async function start(message) {
  if (busy || session) throw new Error("A capture is already active.");
  busy = true;
  let stream, context;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { mandatory: {
      chromeMediaSource: "tab", chromeMediaSourceId: message.streamId,
    } }, video: false });
    context = new AudioContext({ sampleRate: 16000 });
    if (context.sampleRate !== 16000) throw new Error("This browser did not provide 16 kHz audio.");
    await context.audioWorklet.addModule("pcm-worklet.js");
    const node = new AudioWorkletNode(context, "pcm-collector", { processorOptions: { maxSamples: 16000 * message.maxSeconds } });
    const source = context.createMediaStreamSource(stream);
    const muted = context.createGain();
    muted.gain.value = 0;
    // Chrome redirects captured tab audio; explicitly preserve audible playback.
    source.connect(context.destination);
    source.connect(node).connect(muted).connect(context.destination);
    session = { stream, context, node, source, report: { formatVersion: 1, sampleRate: 16000,
      channels: 1, encoding: "pcm_s16le", maxSeconds: message.maxSeconds, tab: message.tab,
      startedWallMs: Date.now(), startedMonotonicMs: performance.now(), status: "recording",
      chunks: [], snapshots: [], userAgent: navigator.userAgent } };
    await saveCapture(null);
    node.port.onmessage = event => {
      if (!session || session.finishing) return;
      if (event.data.type === "complete") { void finish().catch(console.error); return; }
      if (event.data.type === "chunk") {
        const { type, ...chunk } = event.data;
        chunk.observedAfterMs = performance.now() - session.report.startedMonotonicMs;
        session.report.chunks.push(chunk);
        void publish().catch(console.error);
      }
    };
    stream.getAudioTracks()[0].onended = () => { if (session && !session.finishing) node.port.postMessage({ type: "stop" }); };
    let polling = false;
    session.clock = setInterval(async () => {
      if (polling || !session || session.finishing) return;
      const active = session;
      polling = true;
      try {
        const response = await chrome.runtime.sendMessage({ target: "background", type: "snapshot", tabId: message.tab.id });
        if (session === active && !active.finishing) active.report.snapshots.push(response?.snapshot || { error: response?.error, wallMs: Date.now() });
      } catch (error) {
        if (session === active && !active.finishing) active.report.snapshots.push({ error: error.message, wallMs: Date.now() });
      } finally { polling = false; }
    }, 250);
    session.watchdog = setTimeout(() => { void finish("Capture stopped because the audio clock stalled."); }, (message.maxSeconds + 10) * 1000);
    await context.resume();
    await publish();
    return { ok: true };
  } catch (error) {
    clearInterval(session?.clock);
    clearTimeout(session?.watchdog);
    session?.node.disconnect();
    session?.source.disconnect();
    stream?.getTracks().forEach(track => track.stop());
    if (context && context.state !== "closed") await context.close();
    session = null;
    throw error;
  } finally { busy = false; }
}

chrome.runtime.onMessage.addListener((message, sender, reply) => {
  if (message?.target !== "offscreen" || sender.id !== chrome.runtime.id
    || sender.url !== chrome.runtime.getURL("background.js")) return;
  if (message.type === "status") { reply({ active: Boolean(session) || busy }); return; }
  if (message.type === "stop") { session?.node.port.postMessage({ type: "stop" }); reply({ ok: true }); return; }
  if (message.type !== "start") return;
  start(message).then(reply, error => reply({ ok: false, error: error.message }));
  return true;
});
