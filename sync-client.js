// Optional local timestamp layer. Plain lyric fetching remains independently usable.
(() => {
  "use strict";
  let current = null;
  let state = null;
  let timer = null;
  let selected = null;
  let manualUntil = 0;
  let stateRevision = 0;

  function effectiveState() {
    if (state?.status === "cached" && state.track_key === current?.track.key) return state;
    return current?.remoteTimings ? { status: "cached", track_key: current.track.key, timings: current.remoteTimings } : state;
  }

  function updateState(nextState) {
    state = nextState;
    clearInterval(timer); timer = null;
    if (effectiveState()?.status === "cached" && !document.hidden) timer = setInterval(paint, 100);
    paint();
  }

  function snapshot() {
    const clock = playbackSnapshot();
    const expectedHref = current ? JSON.parse(current.track.key)[0] : null;
    if (!current || (clock.trackHref && clock.trackHref !== expectedHref)
      || (!clock.trackHref && clock.track !== current.track.title)) return { ...clock, track: null };
    const slider = document.querySelector('[data-testid="playback-progressbar"] input[type="range"]');
    const maximum = Number(slider?.getAttribute("max"));
    const duration = maximum > 0 ? maximum / 1000 : null;
    return { ...clock, track: { ...current.track, duration }, lines: current.lines };
  }

  function clear() {
    if (selected) {
      selected.removeAttribute("aria-current");
      selected.style.color = "";
      selected.style.fontWeight = "";
    }
    selected = null;
  }

  function paint() {
    if (document.hidden || !current?.output.isConnected) { clear(); return; }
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
    attach(track, output) {
      const lines = track.lyrics.split(/\r?\n/).map(line => line.trim()).filter(Boolean);
      if (current?.track.key === track.key && current.output === output) return;
      clear();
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
      current = { track: { key: track.key, title: track.title, artist: track.artist }, output, lines, nodes,
        remoteTimings: track.timings || null };
      updateState(state);
      for (const name of ["wheel", "touchstart", "pointerdown"]) {
        output.addEventListener(name, () => { manualUntil = Date.now() + 15000; }, { passive: true });
      }
      const revision = stateRevision;
      void chrome.runtime.sendMessage({ type: "syncGetState" }).then(response => {
        if (revision === stateRevision && current?.output === output) updateState(response?.state || null);
      }).catch(() => {});
    },
  };

  chrome.runtime.onMessage.addListener((message, sender, reply) => {
    if (sender.id !== chrome.runtime.id) return;
    if (message?.type === "syncSnapshot") { reply(snapshot()); return; }
    if (message?.type === "syncState") {
      stateRevision++;
      updateState(message.state);
    }
  });
  document.addEventListener("visibilitychange", () => updateState(state));
  window.addEventListener("pagehide", () => { clearInterval(timer); clear(); });
})();
