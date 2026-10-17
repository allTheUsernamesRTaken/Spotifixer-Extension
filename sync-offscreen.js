const SERVICE = "http://127.0.0.1:43128";
// Received PCM only, during explicit tab capture. Twelve one-second packets
// occupy at most 384 kB while a new track's lyric provider is still loading.
const PREROLL_PACKETS = 12;
let active = null;
let starting = false;

async function api(session, path, body = null) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 4000);
  try {
    const response = await fetch(SERVICE + path, { method: body === null ? "GET" : "POST",
      headers: { "X-Spotifixer-Key": session.key, ...(typeof body === "string" ? { "Content-Type": "application/json" } : {}) },
      body, signal: controller.signal, credentials: "omit" });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Local helper request failed.");
    return result;
  } finally { clearTimeout(timeout); }
}

function publish(session, state, stopped = false) {
  if (active !== session || (session.stopping && !stopped)) return Promise.resolve();
  if (session.streaming) state = { ...state, capture_id: session.captureToken, capture_epoch: session.epoch };
  session.state = state;
  return chrome.runtime.sendMessage({ type: "syncProgress", state, stopped, captureToken: session.captureToken });
}

async function stop(session, reason = null) {
  if (!session || session.stopping) return;
  session.stopping = true;
  clearInterval(session.clock); clearTimeout(session.watchdog);
  session.queue.length = 0;
  session.preroll.length = 0;
  session.stream?.getTracks().forEach(track => track.stop());
  session.source?.disconnect(); session.node?.disconnect();
  if (session.context && session.context.state !== "closed") await session.context.close();
  if (session.remote?.id && session.remote.status === "recording") {
    void api(session, `/sessions/${session.remote.id}/cancel`, "").catch(() => {});
  }
  await publish(session, { status: "plain", track_key: session.snapshot?.track?.key,
    reason: reason || "Local sync stopped.", timings: null }, true).catch(() => {});
  if (active === session) active = null;
}

function resetAudio(session) {
  session.epoch++;
  session.node?.port.postMessage({ type: "reset", epoch: session.epoch });
  session.queue.length = 0;
  session.preroll = [];
  session.prerollExpired = false;
  session.prerollDebt = 0;
}

function beginTrack(session, snapshot) {
  const previous = session.remote;
  resetAudio(session);
  session.remote = null;
  session.remoteTrack = snapshot?.track?.key || null;
  session.sequence = 0;
  session.hadPlayback = snapshot?.paused === false;
  session.playingSince = session.hadPlayback ? Date.now() : null;
  session.lastPCMAt = null;
  if (session.streaming) void publish(session, { status: 'plain', track_key: snapshot?.track?.key, timings: null });
  if (previous?.status === "recording") void api(session, `/sessions/${previous.id}/cancel`, "").catch(() => {});
}

async function selectTrack(session, snapshot, preserveAudio = false) {
  if (!preserveAudio) beginTrack(session, snapshot);
  const epoch = session.epoch;
  if (snapshot.providerTimings) {
    resetAudio(session);
    session.remoteTrack = snapshot.track.key;
    session.remote = { status: "provider", track_key: snapshot.track.key, timings: null };
    await publish(session, session.remote);
    return;
  }
  const request = JSON.stringify({ track: snapshot.track, lines: snapshot.lines,
    mode: session.streaming ? 'first-listen experimental' : 'completed-recording cache' });
  // Expired history may still have a cache, but must never pretend to be a
  // complete playthrough. A seek back to the start resets this condition.
  const expired = session.prerollExpired;
  let remote = await api(session, expired && !session.streaming ? "/cache" : "/sessions", request);
  if (active !== session || session.stopping || session.epoch !== epoch) return;
  if (!session.streaming && remote.status !== "cached" && (expired || session.prerollExpired)) {
    if (remote.status === "recording") void api(session, `/sessions/${remote.id}/cancel`, "").catch(() => {});
    remote = { status: "plain", track_key: snapshot.track.key, timings: null,
      reason: "Lyrics arrived after the audio buffer expired. Restart the song to learn timestamps." };
  }
  session.remote = remote;
  session.remoteTrack = snapshot.track.key;
  if (remote.status === "recording") {
    session.prerollDebt = session.preroll.length;
    session.queue.push(...session.preroll);
  }
  session.preroll = [];
  await publish(session, remote);
  if (remote.status === "recording") void drain(session);
}

async function drain(session) {
  if (session.processing) return session.drainDone;
  session.processing = true;
  session.drainDone = new Promise(resolve => { session.resolveDrain = resolve; });
  try {
    while (active === session && !session.stopping && session.queue.length) {
      const packet = session.queue.shift();
      if (packet.epoch !== session.epoch || !session.remote || session.remote.status !== "recording") continue;
      const id = session.remote.id;
      let remote = await api(session, `/sessions/${id}/pcm?sequence=${session.sequence}&position=${packet.position}&paused=${packet.paused ? 1 : 0}`, packet.pcm);
      if (session.epoch !== packet.epoch || active !== session || session.stopping) continue;
      session.sequence++;
      if (packet.preroll) session.prerollDebt = Math.max(0, session.prerollDebt - 1);
      if (remote.status === "ready_to_align") remote = await api(session, `/sessions/${id}/finish`, "");
      if (session.epoch !== packet.epoch || active !== session || session.stopping) continue;
      if (session.streaming) remote.expires_at_ms = Math.min(packet.capturedAt + 480,
        Date.now() + Math.max(0, Math.min(.48, remote.prediction_ttl_seconds || 0)) * 1000);
      session.remote = remote;
      await publish(session, remote);
    }
  } catch {
    await stop(session, "Local helper disconnected. Plain lyrics remain available.");
  } finally { session.processing = false; session.resolveDrain(); }
}

async function flushBoundary(session, previous) {
  if (!session.node || session.remote?.status !== "recording"
    || previous.positionSeconds < previous.track.duration - 1.5) return;
  const requestId = crypto.randomUUID();
  session.finishing = true;
  let timer;
  try {
    await Promise.race([
      new Promise(resolve => {
        session.flush = { requestId, epoch: session.epoch, position: previous.track.duration, resolve };
        session.node.port.postMessage({ type: "flush", requestId });
      }),
      new Promise(resolve => { timer = setTimeout(resolve, 5000); }),
    ]);
  } finally { clearTimeout(timer); session.flush = null; session.finishing = false; }
}

async function poll(session) {
  if (session.polling || active !== session || session.stopping) return;
  session.polling = true;
  try {
    const snapshot = await chrome.runtime.sendMessage({ type: "syncClock", captureToken: session.captureToken });
    if (active !== session || session.stopping) return;
    if (!snapshot?.track) {
      if (session.snapshot?.track) await flushBoundary(session, session.snapshot);
      if (active !== session || session.stopping) return;
      if (session.remoteTrack || session.snapshot?.track) beginTrack(session, snapshot);
      session.snapshot = snapshot;
      await publish(session, { status: "plain", reason: "Waiting for this track's plain lyrics.", timings: null });
      return;
    }
    const previous = session.snapshot;
    const sought = previous?.track?.key === snapshot.track.key && Number.isFinite(previous.positionSeconds)
      && Number.isFinite(snapshot.positionSeconds)
      && Math.abs(snapshot.positionSeconds - previous.positionSeconds - (previous.paused === false ? (snapshot.wallMs - previous.wallMs) / 1000 : 0)) > 1;
    if (previous?.track?.key !== snapshot.track.key && previous?.track) {
      await flushBoundary(session, previous);
      if (active !== session || session.stopping) return;
    }
    session.snapshot = snapshot;
    if (snapshot.track.key !== session.remoteTrack || (sought && !["cached", "provider"].includes(session.remote?.status))
      || (session.streaming && previous && previous.paused !== snapshot.paused)) {
      beginTrack(session, snapshot);
    }
    if (snapshot.paused === false) {
      session.hadPlayback = true;
      session.playingSince ??= Date.now();
    }
    if (session.remote?.status === 'recording' && snapshot.paused === false
      && Date.now()-(session.lastPCMAt ?? session.playingSince) > 8000) {
      await stop(session, 'No tab audio arrived. Restart local sync to try again.');
      return;
    }
    if (!snapshot.lines?.length) {
      if (previous?.paused !== snapshot.paused) resetAudio(session);
      await publish(session, { status: "plain", track_key: snapshot.track.key,
        reason: "Waiting for this track's plain lyrics.", timings: null });
    } else if (!session.remote) {
      await selectTrack(session, snapshot, true);
    } else if (!session.streaming && snapshot.paused && session.hadPlayback && session.remote.status === "recording"
      && snapshot.positionSeconds < snapshot.track.duration - .5) {
      session.remote = await api(session, `/sessions/${session.remote.id}/cancel`, "");
      await publish(session, session.remote);
    } else if (["queued", "aligning"].includes(session.remote.status) && Date.now() - session.lastStatusPoll > 3000) {
      session.lastStatusPoll = Date.now();
      const epoch = session.epoch;
      const remote = await api(session, `/sessions/${session.remote.id}/status`);
      if (active === session && epoch === session.epoch && !session.stopping) {
        session.remote = remote;
        await publish(session, remote);
      }
    }
  } catch {
    await stop(session, "Local sync lost the player or helper. Plain lyrics remain available.");
  } finally { session.polling = false; }
}

async function start(message) {
  if (starting || active) throw new Error("Local capture is already active.");
  starting = true;
  const session = { key: message.key, captureToken: message.captureToken, snapshot: message.snapshot, streaming: message.streaming === true,
    queue: [], preroll: [], epoch: 0, sequence: 0, lastStatusPoll: 0 };
  active = session;
  try {
    await selectTrack(session, message.snapshot);
    session.stream = await navigator.mediaDevices.getUserMedia({ audio: { mandatory: {
      chromeMediaSource: "tab", chromeMediaSourceId: message.streamId,
    } }, video: false });
    const context = session.context = new AudioContext({ sampleRate: 16000 });
    if (context.sampleRate !== 16000) throw new Error("The browser did not provide 16 kHz audio.");
    await context.audioWorklet.addModule("sync-pcm-worklet.js");
    const node = session.node = new AudioWorkletNode(context, "sync-pcm", {
      processorOptions: { packetSamples: session.streaming ? 3840 : 16000 },
    });
    node.port.postMessage({ type: "reset", epoch: session.epoch });
    const source = session.source = context.createMediaStreamSource(session.stream);
    const muted = context.createGain(); muted.gain.value = 0;
    source.connect(context.destination);
    source.connect(node).connect(muted).connect(context.destination);
    node.port.onmessage = event => {
      if (event.data.flushed) {
        const flush = session.flush;
        if (!flush || flush.requestId !== event.data.flushed || flush.epoch !== event.data.epoch) return;
        if (active === session && !session.stopping && event.data.pcm.byteLength) {
          session.queue.push({ pcm: event.data.pcm, epoch: flush.epoch, position: flush.position, paused: false, capturedAt: Date.now() });
          void drain(session).finally(flush.resolve);
        } else {
          // A final full packet can still be awaiting its HTTP acknowledgement
          // when the worklet has no partial tail. Preserve its finish request
          // before poll() advances the track epoch.
          void drain(session).finally(flush.resolve);
        }
        return;
      }
      if (active !== session || session.stopping || event.data.epoch !== session.epoch
        || (session.remote && session.remote.status !== "recording")) return;
      if (event.data.pcm.byteLength) session.lastPCMAt = Date.now();
      if (session.finishing) return;
      const snapshot = session.snapshot;
      if (!snapshot?.track) return;
      if (!session.sequence && snapshot.paused) return;
      if (!Number.isFinite(snapshot.positionSeconds) || Date.now() - snapshot.wallMs > 750) { void stop(session, "Playback clock unavailable."); return; }
      const position = Math.min(snapshot.track.duration, snapshot.positionSeconds + (snapshot.paused === false ? (Date.now() - snapshot.wallMs) / 1000 : 0));
      const packet = { pcm: event.data.pcm, epoch: session.epoch, position, paused: snapshot.paused !== false, capturedAt: Date.now() };
      if (!session.remote) {
        if (session.prerollExpired) return;
        if (session.preroll.length >= (session.streaming ? 50 : PREROLL_PACKETS)) {
          session.preroll.length = 0; session.prerollExpired = true;
        } else session.preroll.push({ ...packet, preroll: true });
        return;
      }
      session.queue.push(packet);
      if (session.queue.length > 2 + session.prerollDebt) { void stop(session, "Local helper is too slow. Plain lyrics remain available."); return; }
      void drain(session);
    };
    session.stream.getAudioTracks()[0].onended = () => { void stop(session, "Tab capture ended."); };
    session.clock = setInterval(() => { void poll(session); }, 250);
    session.watchdog = setTimeout(() => { void stop(session, "Local capture stopped after 20 minutes."); }, 1200000);
    await poll(session);
    if (active !== session || session.stopping) throw new Error("Local capture did not remain active.");
    await context.resume();
    return { ok: true };
  } catch (error) { await stop(session, error.message); throw error; }
  finally { starting = false; }
}

chrome.runtime.onMessage.addListener((message, sender, reply) => {
  if (sender.id !== chrome.runtime.id || sender.url !== chrome.runtime.getURL("background.js")) return;
  if (message?.type === "syncOffscreenStatus") { reply({ ready: true, active: Boolean(active) || starting }); return; }
  if (message?.type === "syncOffscreenStart") { start(message).then(reply, error => reply({ ok: false, error: error.message })); return true; }
  if (message?.type === "syncOffscreenStop") { stop(active).then(() => reply({ ok: true })); return true; }
});
