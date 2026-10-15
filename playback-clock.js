// Self-contained because chrome.scripting serializes this function into the tab.
function playbackSnapshot() {
  const wallMs = Date.now();
  const spotify = location.origin === "https://open.spotify.com";
  const media = [...document.querySelectorAll("audio,video")].find(item => !item.paused)
    || document.querySelector("audio,video");
  const state = globalThis.__spotifixerCaptureClock ||= { events: [], attached: new WeakSet() };
  if (media && !state.attached.has(media)) {
    state.attached.add(media);
    for (const name of ["play", "pause", "seeking", "seeked", "ended", "ratechange"]) {
      media.addEventListener(name, () => {
        state.events.push({ type: name, wallMs: Date.now(), positionSeconds: media.currentTime });
        if (state.events.length > 24) state.events.shift();
      });
    }
  }
  const text = document.querySelector('[data-testid="playback-position"]')?.textContent?.trim();
  const parts = text?.split(":").map(Number);
  const displayed = parts?.length >= 2 && parts.length <= 3 && parts.every(Number.isFinite)
    ? parts.reduce((seconds, part) => seconds * 60 + part, 0) : null;
  const slider = document.querySelector('[data-testid="playback-progressbar"] input[type="range"]');
  // Spotify's range step rounds .value to 5-second increments. Its rendered
  // value attribute retains the UI's millisecond value. Neither is sample-accurate.
  const attribute = slider?.getAttribute("value");
  const milliseconds = attribute === null || attribute === undefined || attribute === "" ? NaN : Number(attribute);
  const maximum = Number(slider?.getAttribute("max"));
  const sliderSeconds = Number.isFinite(milliseconds) && milliseconds >= 0 && maximum > 0
    && milliseconds <= maximum && (displayed === null || Math.abs(milliseconds / 1000 - displayed) <= 2)
    ? milliseconds / 1000 : null;
  const label = document.querySelector('[data-testid="control-button-playpause"]')?.getAttribute("aria-label");
  const paused = label === "Play" ? true : label === "Pause" ? false : null;
  const title = document.querySelector('[data-testid="context-item-info-title"]')?.textContent?.trim() || document.title;
  const trackHref = document.querySelector('[data-testid="context-item-info-title"] a')?.getAttribute("href") || null;
  let position = sliderSeconds ?? displayed;
  let source = sliderSeconds !== null ? "spotify-progress-slider" : displayed !== null ? "spotify-dom-seconds" : "unavailable";
  // Current Spotify renders a one-second-ahead animation endpoint in .value's
  // attribute. The text is the current floored second. Anchor at each received
  // endpoint and interpolate only within that advertised animation interval.
  const progress = document.querySelector('[data-testid="playback-progressbar"] [data-testid="progress-bar"]');
  const durationStyle = progress?.style.getPropertyValue("--progress-bar-duration").trim();
  const durationMatch = /^(\d+(?:\.\d+)?)(ms|s)$/.exec(durationStyle || "");
  const interval = durationMatch ? Number(durationMatch[1]) / (durationMatch[2] === "ms" ? 1000 : 1) : 0;
  const identity = JSON.stringify([trackHref, title]);
  if (spotify && paused === false && sliderSeconds !== null && displayed !== null && interval > 0 && interval <= 2) {
    let anchor = state.spotifyAnchor;
    if (!anchor || anchor.identity !== identity || anchor.target !== sliderSeconds || anchor.paused !== false) {
      // On resume Spotify can change the button before updating the range.
      // That unchanged paused value is the current position, not a future
      // animation endpoint. Do not briefly jump one second backwards.
      const resumed = anchor?.paused === true && anchor.identity === identity && anchor.target === sliderSeconds;
      anchor = state.spotifyAnchor = { identity, target: sliderSeconds, wallMs, paused: false,
        start: sliderSeconds - (resumed ? 0 : interval), ceiling: sliderSeconds + (resumed ? interval : 0) };
    }
    const elapsed = Math.max(0, (wallMs - anchor.wallMs) / 1000);
    position = elapsed <= interval + .75 ? Math.max(0, Math.min(anchor.ceiling, anchor.start + elapsed)) : null;
    source = position === null ? "unavailable" : "spotify-animated-progress";
  } else if (spotify) {
    state.spotifyAnchor = { identity, target: sliderSeconds, paused };
  }
  return { wallMs, positionSeconds: spotify ? position : media?.currentTime ?? null,
    positionSource: spotify ? source
      : media ? "media-element" : "unavailable",
    displayedPositionSeconds: displayed,
    paused: spotify ? paused : media?.paused ?? null,
    playbackRate: spotify ? null : media?.playbackRate ?? null,
    // A Spotify page can contain a short looping Canvas video. Its clock and
    // seeking events describe that video, not the song; retain only as diagnostics.
    mediaElement: media ? { tag: media.tagName, positionSeconds: media.currentTime,
      durationSeconds: Number.isFinite(media.duration) ? media.duration : null } : null,
    track: title, trackHref,
    mediaEvents: state.events.splice(0) };
}
