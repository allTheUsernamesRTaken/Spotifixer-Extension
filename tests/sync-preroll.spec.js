const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { test, expect } = require('@playwright/test');

async function capture({ streaming = false } = {}) {
  let now = 10000, listener, worklet;
  let snapshot = { track: { key: 'old', duration: 60 }, lines: ['old'],
    positionSeconds: 0, paused: true, wallMs: now };
  const requests = [], states = [];
  const scope = vm.createContext({
    Date: class extends Date { static now() { return now; } },
    AbortController, setTimeout, clearTimeout, setInterval: () => 1, clearInterval() {},
    crypto: { randomUUID: () => 'flush' },
    AudioContext: class {
      constructor() { this.sampleRate = 16000; this.state = 'running'; this.destination = {};
        this.audioWorklet = { addModule: async () => {} }; }
      createMediaStreamSource() { return { connect: target => target, disconnect() {} }; }
      createGain() { return { gain: {}, connect() {} }; }
      async resume() {}
      async close() { this.state = 'closed'; }
    },
    AudioWorkletNode: class {
      constructor(context, name, options) { worklet = this; this.packetSamples = options.processorOptions.packetSamples; this.port = { postMessage: message => {
        if (message.type === 'reset') this.epoch = message.epoch;
      } }; }
      connect(target) { return target; }
      disconnect() {}
    },
    navigator: { mediaDevices: { getUserMedia: async () => ({
      getAudioTracks: () => [{}], getTracks: () => [{ stop() {} }],
    }) } },
    chrome: { runtime: { id: 'test', getURL: name => name,
      onMessage: { addListener: value => { listener = value; } },
      sendMessage: async message => {
        if (message.type === 'syncClock') return snapshot;
        states.push(message.state);
      },
    } },
    fetch: async (url, options) => {
      const parsed = new URL(url);
      const body = options.body;
      requests.push({ path: parsed.pathname, query: parsed.search,
        body: typeof body === 'string' ? body : Array.from(new Int16Array(body || 0)).slice(0, 2) });
      let result;
      if (parsed.pathname === '/sessions') {
        const request = JSON.parse(body);
        result = { id: request.track.key, track_key: request.track.key,
          status: !streaming && request.track.key === 'old' ? 'cached' : 'recording' };
      } else if (parsed.pathname.endsWith('/pcm')) {
        if (scope.holdPCM) await new Promise(resolve => { scope.releasePCM = resolve; });
        result = { id: 'next', status: 'recording', ...(streaming ? {
          mode: 'first-listen experimental', line_index: 0, prediction: { line_index: 0, audio_endpoint: Number(parsed.searchParams.get('position')) },
          prediction_ttl_seconds: .48, generation: 1, sequence: Number(parsed.searchParams.get('sequence')) + 1,
        } : {}) };
      }
      else if (parsed.pathname.endsWith('/cancel') || parsed.pathname === '/cache') result = { status: 'plain' };
      else throw new Error('Unexpected helper request: ' + parsed.pathname);
      return { ok: true, json: async () => result };
    },
  });
  vm.runInContext(fs.readFileSync(path.join(__dirname, '../sync-offscreen.js'), 'utf8') +
    '\nglobalThis.tick = () => poll(active); globalThis.inspect = () => active; globalThis.waitDrain = () => drain(active);', scope);
  const started = await new Promise(resolve => listener({ type: 'syncOffscreenStart', key: 'local',
    captureToken: 'token', snapshot, streaming }, { id: 'test', url: 'background.js' }, resolve));
  expect(started).toEqual({ ok: true });
  return { requests, states, scope, packetSamples: worklet.packetSamples,
    stop: () => new Promise(resolve => listener({ type: 'syncOffscreenStop' }, { id: 'test', url: 'background.js' }, resolve)),
    async clock(position, { key = 'next', lines = [], paused = false, providerTimings = false,
      elapsed = 1000 } = {}) {
      now += elapsed;
      snapshot = { track: key ? { key, duration: 60 } : null, lines, positionSeconds: position,
        paused, providerTimings, wallMs: now };
      await scope.tick();
    },
    packet(marker = 1, epoch = worklet.epoch) {
      const pcm = new Int16Array(streaming ? 3840 : 16000); pcm.fill(marker);
      worklet.port.onmessage({ data: { epoch, pcm: pcm.buffer } });
    },
    async settle() { await new Promise(resolve => setImmediate(resolve)); await scope.waitDrain(); },
  };
}

test('late lyrics preserve the opening PCM packets in order without mixing tracks', async () => {
  const c = await capture();
  await c.clock(0);
  expect(c.requests.filter(r => r.path === '/sessions')).toHaveLength(1);
  const epoch = c.scope.inspect().epoch;
  for (let second = 1; second <= 3; second++) { await c.clock(second); c.packet(second); }
  expect(c.requests.filter(r => r.path.endsWith('/pcm'))).toEqual([]);
  await c.clock(3, { lines: ['new lyrics'], elapsed: 0 });
  await c.settle();
  expect(c.requests.filter(r => r.path === '/sessions')).toHaveLength(2);
  const packets = c.requests.filter(r => r.path.endsWith('/pcm'));
  expect(packets.map(r => r.body[0])).toEqual([1, 2, 3]);
  expect(packets.map(r => new URLSearchParams(r.query).get('position'))).toEqual(['1', '2', '3']);
  expect(packets.map(r => new URLSearchParams(r.query).get('sequence'))).toEqual(['0', '1', '2']);
  c.packet(99, epoch - 1);
  await c.settle();
  expect(c.requests.filter(r => r.path.endsWith('/pcm'))).toHaveLength(3);
});

test('provider timestamps discard waiting PCM without uploading a recording', async () => {
  const c = await capture();
  await c.clock(0); await c.clock(1); c.packet(7);
  await c.clock(1, { lines: ['provider lyrics'], providerTimings: true, elapsed: 0 });
  await c.settle();
  expect(c.requests.filter(r => r.path === '/sessions')).toHaveLength(1);
  expect(c.requests.filter(r => r.path.endsWith('/pcm'))).toEqual([]);
  expect(c.scope.inspect().preroll).toEqual([]);
  expect(c.states.at(-1).status).toBe('provider');
});

test('pending audio is bounded and an expired opening asks for a restart', async () => {
  const c = await capture();
  await c.clock(0);
  for (let second = 1; second <= 12; second++) { await c.clock(second); c.packet(second); }
  expect(c.scope.inspect().preroll.reduce((bytes, packet) => bytes + packet.pcm.byteLength, 0)).toBe(384000);
  await c.clock(13); c.packet(13);
  expect(c.scope.inspect().preroll).toEqual([]);
  await c.clock(13, { lines: ['new lyrics'], elapsed: 0 }); await c.settle();
  expect(c.requests.filter(r => r.path.endsWith('/pcm'))).toEqual([]);
  expect(c.states.at(-1).reason).toMatch(/restart/i);
  await c.clock(0, { lines: ['new lyrics'] });
  await c.clock(1, { lines: ['new lyrics'] }); c.packet(42); await c.settle();
  expect(c.requests.filter(r => r.path.endsWith('/pcm')).map(r => r.body[0])).toEqual([42]);
});

test('pause and seek while waiting discard earlier PCM before a restart', async () => {
  const c = await capture();
  await c.clock(0); await c.clock(1); c.packet(10);
  await c.clock(1, { paused: true }); c.packet(20);
  await c.clock(0, { paused: true });
  await c.clock(0); await c.clock(1); c.packet(30);
  await c.clock(1, { lines: ['new lyrics'], elapsed: 0 }); await c.settle();
  expect(c.requests.filter(r => r.path.endsWith('/pcm')).map(r => r.body[0])).toEqual([30]);
});

test('an unknown or replaced track cannot contribute PCM to the next transcript', async () => {
  const c = await capture();
  await c.clock(0); await c.clock(1); c.packet(10);
  await c.clock(0, { key: null }); c.packet(20);
  await c.clock(0, { key: 'third' }); await c.clock(1, { key: 'third' }); c.packet(30);
  await c.clock(1, { key: 'third', lines: ['third lyrics'], elapsed: 0 }); await c.settle();
  expect(c.requests.filter(r => r.path.endsWith('/pcm')).map(r => r.body[0])).toEqual([30]);
  expect(c.requests.filter(r => r.path.endsWith('/pcm'))[0].path).toBe('/sessions/third/pcm');
});

test('pausing after playback starts invalidates an attempt even if no PCM arrived', async () => {
  const c = await capture();
  await c.clock(0, { lines: ['new lyrics'] });
  await c.clock(1, { lines: ['new lyrics'], paused: true });
  expect(c.states.at(-1).status).toBe('plain');
  expect(c.requests.some(r => r.path === '/sessions/next/cancel')).toBe(true);
});

test('a playing tab with no received audio releases capture after eight seconds', async () => {
  const c = await capture();
  await c.clock(0, { lines: ['new lyrics'] });
  await c.clock(9, { lines: ['new lyrics'], elapsed: 9000 });
  expect(c.scope.inspect()).toBeNull();
  expect(c.states.at(-1).reason).toMatch(/No tab audio arrived/);
});

test('explicit live mode uses240ms packets and reacquires after pause or seek', async () => {
  const c = await capture({ streaming: true });
  expect(c.packetSamples).toBe(3840);
  await c.clock(0, { lines: ['new lyrics'] });
  await c.clock(.24, { lines: ['new lyrics'], elapsed: 240 });c.packet(7);await c.settle();
  expect(JSON.parse(c.requests.filter(r => r.path === '/sessions').at(-1).body).mode).toBe('first-listen experimental');
  const before = c.states.at(-1);
  expect(before.mode).toBe('first-listen experimental');expect(before.expires_at_ms).toBeGreaterThan(0);
  await c.clock(.24, { lines: ['new lyrics'], paused: true, elapsed: 0 });
  expect(c.states.at(-1).line_index).toBeUndefined();
  await c.clock(.24, { lines: ['new lyrics'], elapsed: 0 });
  await c.clock(.48, { lines: ['new lyrics'], elapsed: 240 });c.packet(8);await c.settle();
  expect(c.states.at(-1).capture_epoch).toBeGreaterThan(before.capture_epoch);
  expect(c.requests.filter(r => r.path.endsWith('/pcm')).map(r => new URLSearchParams(r.query).get('sequence'))).toEqual(['0','0']);
  const epoch=c.scope.inspect().epoch;
  await c.clock(20, { lines: ['new lyrics'], elapsed: 240 });c.packet(99,epoch);
  await c.clock(20.24, { lines: ['new lyrics'], elapsed: 240 });c.packet(9);await c.settle();
  expect(c.requests.filter(r => r.path.endsWith('/pcm')).map(r => r.body[0])).toEqual([7,8,9]);
});

test('live waiting buffer is bounded but expired history permits acquisition at the current position', async () => {
  const c=await capture({streaming:true});await c.clock(0);
  for(let index=1;index<=51;index++){await c.clock(index*.24,{elapsed:240});c.packet(index);}
  expect(c.scope.inspect().prerollExpired).toBe(true);expect(c.scope.inspect().preroll).toEqual([]);
  await c.clock(12.24,{lines:['new lyrics'],elapsed:0});await c.settle();
  expect(c.states.at(-1).status).toBe('recording');
  await c.clock(12.48,{lines:['new lyrics'],elapsed:240});c.packet(55);await c.settle();
  expect(c.requests.filter(r=>r.path.endsWith('/pcm')).map(r=>r.body[0])).toEqual([55]);
});

test('an in-flight live response cannot publish again after capture stops', async () => {
  const c=await capture({streaming:true});await c.clock(0,{lines:['new lyrics']});
  c.scope.holdPCM=true;await c.clock(.24,{lines:['new lyrics'],elapsed:240});c.packet(1);
  await new Promise(resolve=>setImmediate(resolve));expect(c.scope.releasePCM).toBeTruthy();
  await c.stop();const count=c.states.length;expect(c.states.at(-1).status).toBe('plain');
  c.scope.releasePCM();await new Promise(resolve=>setImmediate(resolve));
  expect(c.states).toHaveLength(count);expect(c.scope.inspect()).toBeNull();
});
