// Self-contained because chrome.scripting serializes this function into the tab.
function playbackSnapshot() {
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
  return { wallMs: Date.now(), positionSeconds: spotify ? sliderSeconds ?? displayed : media?.currentTime ?? null,
    positionSource: spotify ? sliderSeconds !== null ? "spotify-progress-slider" : displayed !== null ? "spotify-dom-seconds" : "unavailable"
      : media ? "media-element" : "unavailable",
    displayedPositionSeconds: displayed,
    paused: spotify ? label === "Play" ? true : label === "Pause" ? false : null : media?.paused ?? null,
    playbackRate: spotify ? null : media?.playbackRate ?? null,
    // A Spotify page can contain a short looping Canvas video. Its clock and
    // seeking events describe that video, not the song; retain only as diagnostics.
    mediaElement: media ? { tag: media.tagName, positionSeconds: media.currentTime,
      durationSeconds: Number.isFinite(media.duration) ? media.duration : null } : null,
    track: document.querySelector('[data-testid="context-item-info-title"]')?.textContent?.trim() || document.title,
    trackHref: document.querySelector('[data-testid="context-item-info-title"] a')?.getAttribute("href") || null,
    mediaEvents: state.events.splice(0) };
}
