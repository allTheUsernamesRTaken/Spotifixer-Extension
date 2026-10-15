const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { test, expect } = require('@playwright/test');

test('empty boundary flush waits for the final full packet acknowledgement and finish', async () => {
  let acknowledge;
  let finished = 0;
  let listener;
  let worklet;
  const scope = vm.createContext({
    AbortController, setTimeout, clearTimeout, setInterval: () => 1, clearInterval() {},
    crypto: { randomUUID: () => 'boundary' },
    AudioContext: class {
      constructor() { this.sampleRate = 16000; this.state = 'running'; this.destination = {}; this.audioWorklet = { addModule: async () => {} }; }
      createMediaStreamSource() { return { connect: target => target, disconnect() {} }; }
      createGain() { return { gain: {}, connect() {} }; }
      async resume() {}
    },
    AudioWorkletNode: class {
      constructor() {
        worklet = this;
        this.port = { postMessage: message => {
          if (message.type === 'flush') queueMicrotask(() => this.port.onmessage({ data: {
            flushed: message.requestId, epoch: 1, pcm: new ArrayBuffer(0),
          } }));
        } };
      }
      connect(target) { return target; }
    },
    navigator: { mediaDevices: { getUserMedia: async () => ({ getAudioTracks: () => [{}] }) } },
    chrome: { runtime: {
      id: 'test', getURL: name => name,
      onMessage: { addListener: value => { listener = value; } },
      sendMessage: async message => message.type === 'syncClock' ? {
        track: { key: 'song', duration: 10 }, lines: ['line'], paused: false,
        positionSeconds: 9.9, wallMs: Date.now(),
      } : undefined,
    } },
    fetch: async (url) => {
      if (url.endsWith('/sessions')) return { ok: true, json: async () => ({ id: 'one', status: 'recording' }) };
      if (url.includes('/pcm?')) return new Promise(resolve => { acknowledge = () => resolve({ ok: true,
        json: async () => ({ id: 'one', status: 'ready_to_align' }) }); });
      if (url.endsWith('/finish')) { finished++; return { ok: true, json: async () => ({ id: 'one', status: 'aligning' }) }; }
      throw new Error('Unexpected request');
    },
  });
  vm.runInContext(fs.readFileSync(path.join(__dirname, '../sync-offscreen.js'), 'utf8') +
    '\nglobalThis.testBoundary = () => flushBoundary(active, active.snapshot);', scope);
  const started = await new Promise(resolve => listener({ type: 'syncOffscreenStart', key: 'local', captureToken: 'capture',
    snapshot: { track: { key: 'song', duration: 10 }, lines: ['line'], positionSeconds: 9.9, paused: false, wallMs: Date.now() },
  }, { id: 'test', url: 'background.js' }, resolve));
  expect(started).toEqual({ ok: true });
  worklet.port.onmessage({ data: { epoch: 1, pcm: new ArrayBuffer(32000) } });
  expect(acknowledge).toBeTruthy();
  let boundaryDone = false;
  const boundary = scope.testBoundary().then(() => { boundaryDone = true; });
  await new Promise(resolve => setImmediate(resolve));
  expect(boundaryDone).toBe(false);
  expect(finished).toBe(0);
  acknowledge();
  await boundary;
  expect(finished).toBe(1);
  expect(boundaryDone).toBe(true);
});
