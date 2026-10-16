const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { test, expect } = require('@playwright/test');

function worker(fetch, key = 'x'.repeat(32), snapshot = { track: { key: 'one' } }, storage = {}) {
  let listener;
  const scope = vm.createContext({ URL, AbortController, setTimeout, clearTimeout, fetch,
    crypto: require('node:crypto').webcrypto, TextEncoder,
    chrome: { runtime: { id: 'test', getURL: file => `chrome-extension://test/${file}`,
      onMessage: { addListener: fn => { listener = fn; } } },
      storage: { local: { get: async () => ({ ...storage, syncHelperKey: key }),
        set: async value => Object.assign(storage, JSON.parse(JSON.stringify(value))) } },
      tabs: { query: async () => [{ id: 7, url: 'https://open.spotify.com/' }], sendMessage: async () => snapshot,
        onRemoved: { addListener() {} } },
      offscreen: { createDocument: () => { throw new Error('Cache lookup opened capture'); } },
      tabCapture: { getMediaStreamId: () => { throw new Error('Cache lookup requested audio'); } },
    } });
  vm.runInContext(fs.readFileSync(path.join(__dirname, '../sync-background.js'), 'utf8'), scope);
  return { send: (message, sender = { id: 'test', url: 'https://open.spotify.com/', tab: { id: 7 } }) =>
    new Promise(resolve => listener(message, sender, resolve)) };
}

const track = { key: 'one', duration: 10 };
const cached = { status: 'cached', track_key: 'one', timings: [{ text: 'line', start: 1, end: 3 }] };

test('saved local timings load without opening an audio document or capturing a tab', async () => {
  const requests = [];
  const background = worker(async (url, options) => {
    requests.push({ url, options });
    return { ok: true, json: async () => cached };
  });
  expect(await background.send({ type: 'syncLookupCache', track, lines: ['line'] })).toEqual({ state: cached });
  expect(requests).toHaveLength(1);
  expect(requests[0].url).toBe('http://127.0.0.1:43128/cache');
  expect(JSON.parse(requests[0].options.body)).toEqual({ track, lines: ['line'] });
  expect(await background.send({ type: 'syncGetState' })).toEqual({ state: cached, active: false });
  expect(await background.send({ type: 'syncGetState' }, { id: 'test', url: 'chrome-extension://test/popup.html' }))
    .toEqual({ state: cached, active: false });
});

test('cache lookup requires a configured key, Spotify sender and bounded metadata', async () => {
  let calls = 0;
  const fetch = async () => { calls++; throw new Error('offline'); };
  const background = worker(fetch);
  const invalid = await background.send({ type: 'syncLookupCache', track, lines: ['line'] },
    { id: 'test', url: 'https://example.com/', tab: { id: 7 } });
  expect(invalid.ok).toBe(false);
  expect((await background.send({ type: 'syncLookupCache', track: { ...track, duration: Infinity }, lines: ['line'] })).ok).toBe(false);
  expect(calls).toBe(0);
  expect(await worker(fetch, '').send({ type: 'syncLookupCache', track, lines: ['line'] })).toEqual({ state: null });
  expect(calls).toBe(0);
  expect(await background.send({ type: 'syncLookupCache', track, lines: ['line'] })).toEqual({ state: null });
});

test('late old-track lookup cannot replace the new track cached state', async () => {
  let first;
  let calls = 0;
  const next = { ...cached, track_key: 'two' };
  const background = worker(async () => ++calls === 1 ? new Promise(resolve => { first = resolve; })
    : { ok: true, json: async () => next });
  const pending = background.send({ type: 'syncLookupCache', track, lines: ['line'] });
  await new Promise(resolve => setImmediate(resolve));
  await background.send({ type: 'syncLookupCache', track: { ...track, key: 'two' }, lines: ['line'] });
  first({ ok: true, json: async () => cached });
  await pending;
  expect(await background.send({ type: 'syncGetState' })).toEqual({ state: next, active: false });
});

test('provider timestamps are reported without a helper and cannot start audio capture', async () => {
  let calls = 0;
  const background = worker(async () => { calls++; throw new Error('Unexpected helper request'); },
    'x'.repeat(32), { track, lines: ['line'], providerTimings: true });
  const popup = { id: 'test', url: 'chrome-extension://test/popup.html' };
  expect(await background.send({ type: 'syncGetState' }, popup)).toEqual({ state: null, active: false, providerSynced: true });
  expect(await background.send({ type: 'syncStart' }, popup)).toEqual({ ok: true, providerSynced: true });
  expect(calls).toBe(0);
});

test('learned timestamps survive worker restart without a running helper or configured key', async () => {
  const storage = {};
  await worker(async () => ({ ok: true, json: async () => cached }), 'x'.repeat(32), { track }, storage)
    .send({ type: 'syncLookupCache', track, lines: ['line'] });
  const restarted = worker(async () => { throw new Error('Saved extension timings must not contact helper'); }, '', { track }, storage);
  const replay = await restarted.send({ type: 'syncLookupCache', track, lines: ['line'] });
  expect(replay.state?.status).toBe('cached');
  expect(replay.state?.timings).toEqual(cached.timings.map(line => ({ ...line, enabled: true })));
});

test('extension timestamp persistence requires exact lyrics and track and bounded duration jitter', async () => {
  const storage = {};
  await worker(async () => ({ ok: true, json: async () => cached }), 'x'.repeat(32), { track }, storage)
    .send({ type: 'syncLookupCache', track, lines: ['line'] });
  const replay = worker(async () => { throw new Error('No helper'); }, '', { track }, storage);
  expect((await replay.send({ type: 'syncLookupCache', track: { ...track, duration: 10.048 }, lines: ['line'] })).state?.status).toBe('cached');
  for (const changed of [{ track, lines: ['other'] }, { track: { ...track, key: 'two' }, lines: ['line'] },
    { track: { ...track, duration: 10.2 }, lines: ['line'] }]) {
    expect((await replay.send({ type: 'syncLookupCache', ...changed })).state).toBeNull();
  }
});

test('invalid helper segments cannot enter the persistent extension cache', async () => {
  for (const invalid of [
    [{ text: 'line', start: -1, end: 3 }], [{ text: 'line', start: 1, end: Infinity }],
    [{ text: 'line', start: 1, end: 11 }], [{ text: 'line', enabled: false, start: null, end: 1 }],
  ]) {
    const storage = {};
    const response = await worker(async () => ({ ok: true, json: async () => ({ ...cached, timings: invalid }) }),
      'x'.repeat(32), { track }, storage).send({ type: 'syncLookupCache', track, lines: ['line'] });
    expect(response.state).toBeNull();
    expect(storage.syncTimingCacheV1?.entries || []).toHaveLength(0);
  }
});

test('persistent timing cache remains bounded and concurrent tracks do not erase each other', async () => {
  const storage = {};
  const background = worker(async (_, options) => {
    const input = JSON.parse(options.body);
    return { ok: true, json: async () => ({ ...cached, track_key: input.track.key }) };
  }, 'x'.repeat(32), { track }, storage);
  await Promise.all(Array.from({ length: 55 }, (_, index) => background.send({ type: 'syncLookupCache',
    track: { ...track, key: 'track'+index }, lines: ['line'] }, { id: 'test', url: 'https://open.spotify.com/', tab: { id: index } })));
  expect(storage.syncTimingCacheV1?.entries).toHaveLength(50);
  expect(new Set(storage.syncTimingCacheV1.entries.map(entry => entry.state.track_key)).size).toBe(50);
  const replay = worker(async () => { throw new Error('No helper'); }, '', { track }, storage);
  // Hashing and writes complete asynchronously; eviction follows completion
  // order rather than the numeric order of simultaneously requested tracks.
  for (const index of [0, 27, 49]) expect((await replay.send({ type: 'syncLookupCache',
    track: { ...track, key: storage.syncTimingCacheV1.entries[index].state.track_key }, lines: ['line'] })).state?.status).toBe('cached');
});

test('persistent cache enforces its byte bound and refuses corrupted stored timings', async () => {
  const storage = {};
  const lines = Array.from({ length: 100 }, (_, index) => (String(index)+'x'.repeat(497)).slice(0,500));
  const timings = lines.map((text,index) => ({ text, start: index*.05, end: index*.05+.04 }));
  const background = worker(async (_, options) => ({ ok: true,
    json: async () => ({ ...cached, track_key: JSON.parse(options.body).track.key, timings }) }), 'x'.repeat(32), { track }, storage);
  for (let i=0; i<45; i++) await background.send({ type: 'syncLookupCache', track: { ...track, key: 'large'+i }, lines });
  expect(storage.syncTimingCacheV1.entries.length).toBeLessThan(45);
  expect(Buffer.byteLength(JSON.stringify(storage.syncTimingCacheV1))).toBeLessThanOrEqual(2*1024*1024);
  const last = storage.syncTimingCacheV1.entries.at(-1);
  last.state.timings[0].start = -1;
  const replay = worker(async () => { throw new Error('No helper'); }, '', { track }, storage);
  expect((await replay.send({ type: 'syncLookupCache', track: { ...track, key: 'large44' }, lines })).state).toBeNull();
});
