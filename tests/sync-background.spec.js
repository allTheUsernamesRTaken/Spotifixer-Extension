const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { test, expect } = require('@playwright/test');

function worker(fetch, key = 'x'.repeat(32), snapshot = { track: { key: 'one' } }) {
  let listener;
  const scope = vm.createContext({ URL, AbortController, setTimeout, clearTimeout, fetch,
    chrome: { runtime: { id: 'test', getURL: file => `chrome-extension://test/${file}`,
      onMessage: { addListener: fn => { listener = fn; } } },
      storage: { local: { get: async () => ({ syncHelperKey: key }) } },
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
