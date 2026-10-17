// Optional local timestamp layer. Plain lyric fetching remains independently usable.
(() => {
  "use strict";
  let current = null;
  let state = null;
  let timer = null;
  let selected = null;
  let manualUntil = 0;
  let stateRevision = 0;
  let observedTrack = null;
  let captureOrder = null;

  function effectiveState() {
    return current?.remoteTimings ? { status: "cached", track_key: current.track.key, timings: current.remoteTimings } : state;
  }

  function describe() {
    if (!current?.statusNode) return;
    const status = current.remoteTimings ? "Synced lyrics from the provider."
      : state?.track_key !== current.track.key ? "Plain lyrics."
      : state.status === "cached" ? "Estimated sync · saved locally."
      : state.status === "queued" ? "Waiting to generate timestamps for your next listen…"
      : state.status === "aligning" || state.status === "ready_to_align" ? "Generating timestamps for your next listen…"
      : state.mode === "first-listen experimental" && state.status === "recording" ? "Live lyric sync · experimental."
      : state.status === "recording" ? "Learning timestamps for your next listen…"
      : "Plain lyrics.";
    if (current.statusNode.textContent !== status) current.statusNode.textContent = status;
    current.statusNode.hidden = false;
  }

  function updateState(nextState) {
    if (typeof nextState?.capture_id === 'string' && Number.isInteger(nextState.capture_epoch)) {
      if (captureOrder?.id === nextState.capture_id && nextState.capture_epoch < captureOrder.epoch) return;
      if (state?.id === nextState.id && state?.capture_id === nextState.capture_id
        && (nextState.generation < state.generation || nextState.sequence < state.sequence)) return;
      captureOrder = { id: nextState.capture_id, epoch: nextState.capture_epoch };
    }
    state = nextState;
    describe();
    clearInterval(timer); timer = null;
    if ((effectiveState()?.status === "cached" || effectiveState()?.mode === "first-listen experimental")
      && !document.hidden && current?.output.isConnected && !current.detached) timer = setInterval(paint, 100);
    paint();
  }

  function snapshot() {
    const clock = playbackSnapshot();
    const track = observedTrack || current?.track;
    const expectedHref = track ? JSON.parse(track.key)[0] : null;
    if (!track || (clock.trackHref && clock.trackHref !== expectedHref)
      || (!clock.trackHref && clock.track !== track.title)) return { ...clock, track: null };
    const slider = document.querySelector('[data-testid="playback-progressbar"] input[type="range"]');
    const maximum = Number(slider?.getAttribute("max"));
    const duration = maximum > 0 ? maximum / 1000 : null;
    const lyricsReady = current?.track.key === track.key;
    return { ...clock, track: { ...track, duration }, lines: lyricsReady ? current.lines : [],
      providerTimings: Boolean(lyricsReady && current.remoteTimings) };
  }

  function clear() {
    if (selected) {
      selected.removeAttribute("aria-current");
      selected.style.color = "";
      selected.style.fontWeight = "";
    }
    selected = null;
  }

  function detach(output) {
    if (!current || current.output !== output) return;
    clearInterval(timer); timer = null;
    current.cacheObserver?.disconnect();
    current.interactions?.abort();
    current.statusNode = null;
    current.detached = true;
    clear();
    // Keep the bounded track/lyric snapshot for an explicitly started capture.
    // Closing a view releases rendering resources without silently recording
    // a different transcript or interrupting an otherwise valid playthrough.
  }

  function paint() {
    if (!current?.output.isConnected || current.detached) { detach(current?.output); return; }
    if (document.hidden) { clear(); return; }
    const clock = snapshot();
    const prediction = effectiveState();
    let index = null;
    const valid = Array.isArray(prediction?.timings) && prediction.timings.length === current.lines.length
      && prediction.timings.every((line, index) => line.text === current.lines[index]
        && ((line.enabled === false && line.start === null && line.end === null)
        || (Number.isFinite(line.start) && Number.isFinite(line.end) && 0 <= line.start && line.start < line.end
        && line.end <= (clock.track?.duration || 0) + .05
        && (!index || prediction.timings[index - 1].start === null || line.start >= prediction.timings[index - 1].start))));
    if (valid && prediction?.status === "cached" && prediction.track_key === clock.track?.key
      && Number.isFinite(clock.positionSeconds) && clock.paused !== null && !document.hidden) {
      for (let i = 0; i < (prediction.timings?.length || 0); i++) {
        const line = prediction.timings[i];
        if (line.enabled !== false && line.start <= clock.positionSeconds && clock.positionSeconds < line.end) index = i;
      }
    } else if (prediction?.mode === 'first-listen experimental' && prediction.status === 'recording'
      && prediction.track_key === clock.track?.key && clock.paused === false
      && typeof prediction.id === 'string' && typeof prediction.capture_id === 'string'
      && Number.isInteger(prediction.capture_epoch) && Number.isInteger(prediction.generation)
      && Number.isInteger(prediction.sequence) && prediction.generation >= 0 && prediction.sequence >= 0
      && Number.isInteger(prediction.line_index) && prediction.line_index >= 0 && prediction.line_index < current.lines.length
      && prediction.prediction?.line_index === prediction.line_index
      && Number.isFinite(prediction.expires_at_ms) && Date.now() <= prediction.expires_at_ms
      && prediction.expires_at_ms <= Date.now() + 500
      && Number.isFinite(prediction.prediction.audio_endpoint) && Number.isFinite(clock.positionSeconds)
      && Math.abs(prediction.prediction.audio_endpoint - clock.positionSeconds) <= .65) {
      index = prediction.line_index;
    }
    const next = index === null ? null : current.nodes[index];
    if (selected === next) return;
    clear();
    if (next) {
      selected = next;
      selected.setAttribute("aria-current", "true");
      selected.style.color = "#1ed760";
      selected.style.fontWeight = "700";
      if (Date.now() >= manualUntil && typeof next.scrollIntoView === "function") {
        next.scrollIntoView({ block: "nearest", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth" });
      }
    }
  }

  globalThis.SpotifixerSync = {
    detach,
    observeTrack(track) { observedTrack = track; },
    attach(track, output, statusNode = null) {
      const lines = track.lyrics.split(/\r?\n/).map(line => line.trim()).filter(Boolean);
      if (current?.track.key === track.key && current.output === output && !current.detached) return;
      detach(current?.output);
      const nodes = lines.map((line, index) => {
        const span = document.createElement("span");
        span.textContent = line;
        span.dataset.lyricIndex = String(index);
        return span;
      });
      output.replaceChildren(...nodes.flatMap((node, index) => index ? ["\n", node] : [node]));
      // Avoid an ARIA live region re-reading the complete song on every highlight.
      output.setAttribute("role", "region");
      output.setAttribute("aria-label", "Lyrics");
      current = { track: { key: track.key, title: track.title, artist: track.artist }, output, lines, nodes, statusNode,
        remoteTimings: track.timings || null, interactions: new AbortController(), detached: false };
      updateState(state);
      for (const name of ["wheel", "touchstart", "pointerdown"]) {
        output.addEventListener(name, () => { manualUntil = Date.now() + 15000; }, { passive: true, signal: current.interactions.signal });
      }
      const revision = stateRevision;
      void chrome.runtime.sendMessage({ type: "syncGetState" }).then(response => {
        if (revision === stateRevision && current?.output === output) updateState(response?.state || null);
      }).catch(() => {});
      if (!track.timings) {
        const attached = current;
        const progress = document.querySelector('[data-testid="playback-progressbar"]');
        const lookup = () => {
          if (current !== attached || !output.isConnected) { attached.cacheObserver?.disconnect(); return; }
          const duration = Number(progress?.querySelector('input[type="range"]')?.getAttribute('max')) / 1000;
          if (!Number.isFinite(duration) || duration < 1 || duration > 1200 || duration === attached.cacheDuration) return;
          attached.cacheDuration = duration;
          const received = snapshot();
          if (!received.track) return;
          const lookupRevision = stateRevision;
          void chrome.runtime.sendMessage({ type: "syncLookupCache", track: received.track, lines }).then(response => {
            if (lookupRevision === stateRevision && current === attached && attached.cacheDuration === duration
              && response?.state?.status === "cached") {
              stateRevision++;
              updateState(response.state);
            }
          }).catch(() => {});
        };
        // Lyrics can arrive before Spotify knows the duration. Observe that
        // metadata specifically; plain lyrics still have no playback polling.
        if (progress) {
          attached.cacheObserver = new MutationObserver(lookup);
          attached.cacheObserver.observe(progress, { attributes: true, attributeFilter: ['max'], childList: true, subtree: true });
        }
        lookup();
      }
    },
  };

  chrome.runtime.onMessage.addListener((message, sender, reply) => {
    if (sender.id !== chrome.runtime.id) return;
    if (message?.type === "syncSnapshot") {
      reply(message.availabilityOnly ? { track: current?.output.isConnected && !current.detached ? current.track : null,
        providerTimings: Boolean(current?.output.isConnected && !current.detached && current.remoteTimings) } : snapshot());
      return;
    }
    if (message?.type === "syncState") {
      stateRevision++;
      updateState(message.state);
    }
  });
  document.addEventListener("visibilitychange", () => updateState(state));
  window.addEventListener("pagehide", () => detach(current?.output));
})();
