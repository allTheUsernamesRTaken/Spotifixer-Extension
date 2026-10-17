const path = require("node:path");
const { test, expect } = require("@playwright/test");
const root = path.join(__dirname, "..");

async function setup(page) {
  await page.route("https://open.spotify.com/**", route => route.fulfill({ contentType: "text/html", body: `
    <div data-testid="context-item-info-title"><a href="/track/first">First</a></div>
    <span data-testid="playback-position">0:00</span>
    <div data-testid="playback-progressbar"><input type="range" min="0" max="5000" step="5000" value="200"></div>
    <button data-testid="control-button-playpause" aria-label="Pause"></button>
    <div data-spotifixer="lyrics" id="lyrics"></div>` }));
  await page.goto("https://open.spotify.com/");
  await page.evaluate(() => {
    const key = JSON.stringify(["/track/first", "First", "Artist"]);
    window.fixture = { track: { key, title: "First", artist: "Artist", lyrics: "first\nsecond" },
      state: { status: "cached", track_key: key, timings: [{ text: "first", start: .1, end: 1 }, { text: "second", start: 1, end: 2 }] } };
    window.listeners = [];
    window.chrome = { runtime: { id: "test", onMessage: { addListener: listener => window.listeners.push(listener) },
      sendMessage: async () => ({ state: window.fixture.state }) } };
  });
  await page.addScriptTag({ path: path.join(root, "experiments/streaming-input/extension/playback-clock.js") });
  await page.addScriptTag({ path: path.join(root, "sync-client.js") });
  await page.evaluate(() => SpotifixerSync.attach(window.fixture.track, document.querySelector("#lyrics")));
}

test("cached highlighting follows pause/seek and clears in gaps or on track changes", async ({ page }) => {
  await setup(page);
  await expect(page.locator('[aria-current="true"]')).toHaveText("first");
  await page.evaluate(() => {
    document.querySelector("button").setAttribute("aria-label", "Play");
    document.querySelector("input").setAttribute("value", "1200");
    document.querySelector('[data-testid="playback-position"]').textContent = "0:01";
  });
  await expect(page.locator('[aria-current="true"]')).toHaveText("second");
  await page.waitForTimeout(250);
  await expect(page.locator('[aria-current="true"]')).toHaveText("second");
  await page.locator("input").evaluate(node => node.setAttribute("value", "3000"));
  await page.locator('[data-testid="playback-position"]').evaluate(node => node.textContent = "0:03");
  await expect(page.locator('[aria-current="true"]')).toHaveCount(0);
  await page.locator("input").evaluate(node => node.setAttribute("value", "200"));
  await page.locator('[data-testid="playback-position"]').evaluate(node => node.textContent = "0:00");
  await expect(page.locator('[aria-current="true"]')).toHaveText("first");
  await page.locator("a").evaluate(node => node.setAttribute("href", "/track/other"));
  await expect(page.locator('[aria-current="true"]')).toHaveCount(0);
});

test("malformed cache, unknown clock and obsolete state keep plain lyrics", async ({ page }) => {
  await setup(page);
  await expect(page.locator('[aria-current="true"]')).toHaveText("first");
  await page.evaluate(() => {
    const state = { ...fixture.state, timings: [{ text: "wrong", start: 0, end: 4 }] };
    listeners[0]({ type: "syncState", state }, { id: "test" }, () => {});
  });
  await expect(page.locator('[aria-current="true"]')).toHaveCount(0);
  await expect(page.locator("#lyrics")).toHaveText("first\nsecond");
  await page.evaluate(() => listeners[0]({ type: "syncState", state: fixture.state }, { id: "test" }, () => {}));
  await expect(page.locator('[aria-current="true"]')).toHaveText("first");
  await page.locator("button").evaluate(node => node.setAttribute("aria-label", "Unknown"));
  await expect(page.locator('[aria-current="true"]')).toHaveCount(0);
});

test("plain lyrics do not poll the playback DOM while local sync is off", async ({ page }) => {
  await setup(page);
  await page.evaluate(() => {
    listeners[0]({ type: "syncState", state: null }, { id: "test" }, () => {});
    const original = playbackSnapshot;
    window.clockReads = 0;
    window.playbackSnapshot = () => { window.clockReads++; return original(); };
  });
  await page.waitForTimeout(350);
  expect(await page.evaluate(() => window.clockReads)).toBe(0);
});

test("a late status reply cannot overwrite a newer cached prediction", async ({ page }) => {
  await setup(page);
  await page.evaluate(() => {
    chrome.runtime.sendMessage = message => message.type === 'syncLookupCache' ? Promise.resolve({ state: null })
      : new Promise(resolve => { window.resolveOldStatus = resolve; });
    const output = document.createElement("div"); output.id = "replacement"; document.body.append(output);
    SpotifixerSync.attach(fixture.track, output);
    listeners[0]({ type: "syncState", state: fixture.state }, { id: "test" }, () => {});
    window.resolveOldStatus({ state: null });
  });
  await expect(page.locator('#replacement [aria-current="true"]')).toHaveText("first");
});

test("cache-only reply highlights on attachment and a late reply cannot replace a newer track", async ({ page }) => {
  await setup(page);
  await page.evaluate(() => {
    listeners[0]({ type: 'syncState', state: null }, { id: 'test' }, () => {});
    chrome.runtime.sendMessage = message => message.type === 'syncLookupCache'
      ? Promise.resolve({ state: fixture.state }) : Promise.resolve({ state: null });
    const output = document.createElement('div'); output.id = 'cache-only'; document.body.append(output);
    SpotifixerSync.attach(fixture.track, output);
  });
  await expect(page.locator('#cache-only [aria-current="true"]')).toHaveText('first');
  await page.evaluate(() => {
    chrome.runtime.sendMessage = message => message.type === 'syncLookupCache'
      ? new Promise(resolve => { window.resolveOldCache = resolve; }) : Promise.resolve({ state: null });
    const output = document.createElement('div'); output.id = 'pending-cache'; document.body.append(output);
    SpotifixerSync.attach(fixture.track, output);
    const replacement = document.createElement('div'); replacement.id = 'new-track'; document.body.append(replacement);
    chrome.runtime.sendMessage = async () => ({ state: null });
    SpotifixerSync.attach({ ...fixture.track, key: '["/track/other","Other","Artist"]' }, replacement);
    window.resolveOldCache({ state: fixture.state });
  });
  await expect(page.locator('#new-track [aria-current="true"]')).toHaveCount(0);
});

test("automatic cache lookup waits for late duration metadata without polling the playback clock", async ({ page }) => {
  await setup(page);
  await page.evaluate(() => {
    listeners[0]({ type: 'syncState', state: null }, { id: 'test' }, () => {});
    document.querySelector('input').setAttribute('max', '1');
    window.cacheRequests = [];
    chrome.runtime.sendMessage = async message => {
      if (message.type === 'syncLookupCache') { cacheRequests.push(message); return { state: fixture.state }; }
      return { state: null };
    };
    const output = document.createElement('div'); output.id = 'late-duration'; document.body.append(output);
    SpotifixerSync.attach(fixture.track, output);
  });
  expect(await page.evaluate(() => cacheRequests.length)).toBe(0);
  await page.locator('input').evaluate(input => input.setAttribute('max', '5000'));
  await expect(page.locator('#late-duration [aria-current="true"]')).toHaveText('first');
  expect(await page.evaluate(() => cacheRequests.map(message => message.track.duration))).toEqual([5]);
  await page.locator('input').evaluate(input => input.setAttribute('max', '5000'));
  expect(await page.evaluate(() => cacheRequests.length)).toBe(1);
});

test("provider timings highlight without a local helper and survive helper status updates", async ({ page }) => {
  await setup(page);
  await page.evaluate(() => {
    const output = document.createElement("div"); output.id = "provider"; document.body.append(output);
    SpotifixerSync.attach({ ...fixture.track, timings: fixture.state.timings }, output);
    listeners[0]({ type: "syncState", state: null }, { id: "test" }, () => {});
  });
  await expect(page.locator('#provider [aria-current="true"]')).toHaveText("first");
  await page.locator("input").evaluate(node => node.setAttribute("value", "1500"));
  await expect(page.locator('#provider [aria-current="true"]')).toHaveText("second");
  await page.locator("input").evaluate(node => node.setAttribute("value", "3000"));
  await expect(page.locator('#provider [aria-current="true"]')).toHaveCount(0);
});

test("visible mode distinguishes plain lyrics, learning and estimated saved timings", async ({ page }) => {
  await setup(page);
  await page.evaluate(() => {
    const output = document.createElement('div'); output.id = 'mode-lyrics';
    const label = document.createElement('p'); label.id = 'mode-label';
    document.body.append(output, label);
    chrome.runtime.sendMessage = async () => ({ state: null });
    listeners[0]({ type: 'syncState', state: null }, { id: 'test' }, () => {});
    SpotifixerSync.attach(fixture.track, output, label);
  });
  await expect(page.locator('#mode-label')).toHaveText('Plain lyrics.');
  for (const [status, expected] of [
    ['recording', 'Learning timestamps for your next listen…'],
    ['queued', 'Waiting to generate timestamps for your next listen…'],
    ['aligning', 'Generating timestamps for your next listen…'],
    ['cached', 'Estimated sync · saved locally.'],
  ]) {
    await page.evaluate(status => listeners[0]({ type: 'syncState', state: { ...fixture.state, status } }, { id: 'test' }, () => {}), status);
    await expect(page.locator('#mode-label')).toHaveText(expected);
  }
  await page.evaluate(() => listeners[0]({ type: 'syncState', state: { ...fixture.state, track_key: 'obsolete' } }, { id: 'test' }, () => {}));
  await expect(page.locator('#mode-label')).toHaveText('Plain lyrics.');
});

test("provider timestamps retain priority when an older local cache is present", async ({ page }) => {
  await setup(page);
  await page.evaluate(() => {
    const output = document.createElement('div'); output.id = 'priority-lyrics';
    const label = document.createElement('p'); label.id = 'priority-label';
    document.body.append(output, label);
    const timings = [{ text: 'first', start: .5, end: 1 }, { text: 'second', start: 1, end: 2 }];
    SpotifixerSync.attach({ ...fixture.track, timings }, output, label);
    listeners[0]({ type: 'syncState', state: fixture.state }, { id: 'test' }, () => {});
  });
  await expect(page.locator('#priority-lyrics [aria-current]')).toHaveCount(0);
  await expect(page.locator('#priority-label')).toHaveText('Synced lyrics from the provider.');
  await page.locator('input').evaluate(node => node.setAttribute('value', '700'));
  await expect(page.locator('#priority-lyrics [aria-current]')).toHaveText('first');
});

test('popup availability checks report provider sync without polling the playback clock', async ({ page }) => {
  await setup(page);
  const received = await page.evaluate(() => {
    const output = document.createElement('div'); document.body.append(output);
    SpotifixerSync.attach({ ...fixture.track, timings: fixture.state.timings }, output);
    const snapshot = window.playbackSnapshot;
    let reads = 0;
    window.playbackSnapshot = () => { reads++; return snapshot(); };
    let result;
    listeners[0]({ type: 'syncSnapshot', availabilityOnly: true }, { id: 'test' }, value => { result = value; });
    return { ...result, clockReads: reads };
  });
  expect(received.providerTimings).toBe(true);
  expect(received.clockReads).toBe(0);
  expect(received.track.key).toBe('["/track/first","First","Artist"]');
});

test('detaching a closed lyric view releases timers while retaining capture metadata', async ({ page }) => {
  await setup(page);
  const snapshot = await page.evaluate(() => {
    const realSet = window.setInterval, realClear = window.clearInterval;
    window.liveTimers = new Set();
    window.setInterval = (...args) => { const id = realSet(...args); liveTimers.add(id); return id; };
    window.clearInterval = id => { liveTimers.delete(id); realClear(id); };
    listeners[0]({ type: 'syncState', state: fixture.state }, { id: 'test' }, () => {});
    const output = document.querySelector('#lyrics');
    SpotifixerSync.detach(output); output.remove();
    listeners[0]({ type: 'syncState', state: fixture.state }, { id: 'test' }, () => {});
    document.dispatchEvent(new Event('visibilitychange'));
    let snapshot;
    listeners[0]({ type: 'syncSnapshot' }, { id: 'test' }, value => { snapshot = value; });
    const original = playbackSnapshot;
    window.clockReads = 0;
    window.playbackSnapshot = () => { clockReads++; return original(); };
    return snapshot;
  });
  expect(snapshot.lines).toEqual(['first', 'second']);
  expect(snapshot.track.key).toBe('["/track/first","First","Artist"]');
  await page.waitForTimeout(350);
  expect(await page.evaluate(() => ({ timers: liveTimers.size, reads: clockReads }))).toEqual({ timers: 0, reads: 0 });
});

test('reusing a lyric container does not accumulate manual scroll handlers', async ({ page }) => {
  await setup(page);
  const reads = await page.evaluate(() => {
    listeners[0]({ type: 'syncState', state: null }, { id: 'test' }, () => {});
    chrome.runtime.sendMessage = async () => ({ state: null });
    const output = document.querySelector('#lyrics');
    for (let i = 0; i < 6; i++) SpotifixerSync.attach({ ...fixture.track, key: JSON.stringify(['/track/'+i, 'Track'+i, 'Artist']) }, output);
    const original = Date.now;
    let reads = 0;
    Date.now = () => { reads++; return original(); };
    output.dispatchEvent(new WheelEvent('wheel'));
    Date.now = original;
    return reads;
  });
  expect(reads).toBe(1);
});

test('unexpected removal of a cached lyric view also stops its renderer', async ({ page }) => {
  await setup(page);
  await page.evaluate(() => {
    const realSet = window.setInterval, realClear = window.clearInterval;
    window.liveTimers = new Set();
    window.setInterval = (...args) => { const id = realSet(...args); liveTimers.add(id); return id; };
    window.clearInterval = id => { liveTimers.delete(id); realClear(id); };
    listeners[0]({ type: 'syncState', state: fixture.state }, { id: 'test' }, () => {});
    document.querySelector('#lyrics').remove();
  });
  await expect.poll(() => page.evaluate(() => liveTimers.size)).toBe(0);
  await page.evaluate(() => document.dispatchEvent(new Event('visibilitychange')));
  expect(await page.evaluate(() => liveTimers.size)).toBe(0);
});

test('capture snapshots expose new track identity while its lyrics are pending', async ({ page }) => {
  await setup(page);
  const received = await page.evaluate(() => {
    const key = '["/track/next","Next","Artist"]';
    document.querySelector('a').setAttribute('href', '/track/next');
    document.querySelector('a').textContent = 'Next';
    SpotifixerSync.observeTrack({ key, title: 'Next', artist: 'Artist' });
    let result;
    listeners[0]({ type: 'syncSnapshot' }, { id: 'test' }, value => { result = value; });
    return result;
  });
  expect(received.track?.title).toBe('Next');
  expect(received.lines).toEqual([]);
  expect(received.providerTimings).toBe(false);
  await expect(page.locator('[aria-current]')).toHaveCount(0);
});

async function liveState(page) {
  await setup(page);
  await page.evaluate(() => {
    window.testNow = Date.now(); Date.now = () => window.testNow;
    window.live = { id: 'session-one', mode: 'first-listen experimental', status: 'recording',
      track_key: fixture.track.key, capture_id: 'capture-one', capture_epoch: 4,
      generation: 2, sequence: 10, line_index: 1, prediction: { line_index: 1, audio_endpoint: .2 },
      expires_at_ms: testNow + 480, timings: null };
    window.sendLive = state => listeners[0]({ type: 'syncState', state }, { id: 'test' }, () => {});
    sendLive(live);
  });
}

test('received live prediction expires and clears immediately for paused or moved playback', async ({ page }) => {
  await liveState(page);
  await expect(page.locator('[aria-current="true"]')).toHaveText('second');
  await page.evaluate(() => { testNow += 481; document.dispatchEvent(new Event('visibilitychange')); });
  await expect(page.locator('[aria-current="true"]')).toHaveCount(0);
  await page.evaluate(() => { live.expires_at_ms = testNow + 480; live.sequence++; sendLive(live); });
  await expect(page.locator('[aria-current="true"]')).toHaveText('second');
  await page.locator('button').evaluate(node => node.setAttribute('aria-label', 'Play'));
  await expect(page.locator('[aria-current="true"]')).toHaveCount(0);
  await page.evaluate(() => {
    document.querySelector('button').setAttribute('aria-label', 'Pause');
    document.querySelector('input').setAttribute('value', '3500');
    document.querySelector('[data-testid="playback-position"]').textContent = '0:03';
  });
  await expect(page.locator('[aria-current="true"]')).toHaveCount(0);
});

test('older live epochs, model generations and packet sequences cannot restore obsolete highlights', async ({ page }) => {
  await liveState(page);
  for (const fields of [{ capture_epoch: 3, generation: 99, sequence: 999 }, { generation: 1, sequence: 11 }, { sequence: 9 }]) {
    await page.evaluate(fields => sendLive({ ...live, ...fields, line_index: 0,
      prediction: { ...live.prediction, line_index: 0 } }), fields);
    await expect(page.locator('[aria-current="true"]')).toHaveText('second');
  }
  await page.evaluate(() => sendLive({ status: 'plain', track_key: fixture.track.key, timings: null,
    capture_id: live.capture_id, capture_epoch: 5 }));
  await expect(page.locator('[aria-current="true"]')).toHaveCount(0);
  await page.evaluate(() => sendLive(live));
  await expect(page.locator('[aria-current="true"]')).toHaveCount(0);
});

test('malformed live indices, far-future expiry and inconsistent prediction envelopes stay plain', async ({ page }) => {
  await liveState(page);
  for (const fields of [{ line_index: -1 }, { line_index: 2 }, { line_index: 1.1 },
    { expires_at_ms: Number.MAX_SAFE_INTEGER }, { prediction: { line_index: 0, audio_endpoint: .2 } }, { generation: undefined }]) {
    await page.evaluate(fields => { live.sequence++; sendLive({ ...live, ...fields }); }, fields);
    await expect(page.locator('[aria-current="true"]')).toHaveCount(0);
  }
});
