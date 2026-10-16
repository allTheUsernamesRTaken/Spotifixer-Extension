const fs = require('node:fs');
const path = require('node:path');
const { test, expect, chromium } = require('@playwright/test');

test('saved estimates survive an actual extension reload and browser restart without the helper', async () => {
  test.setTimeout(60000);
  const root = path.resolve(__dirname, '..');
  const state = path.join(root, 'local_sync/.state', `reload-qa-${Date.now()}`);
  fs.mkdirSync(state, { recursive: true });
  const options = { channel: 'chromium', headless: true,
    args: [`--disable-extensions-except=${root}`, `--load-extension=${root}`, '--enable-unsafe-extension-debugging'] };
  const fixture = `<!doctype html><title>Test Song • Test Artist</title>
    <style>body{background:#121212;color:white;font:18px system-ui;padding:30px}</style>
    <div data-testid="context-item-info-title"><a href="/track/reload-test">Test Song</a></div>
    <div data-testid="context-item-info-subtitles"><a>Test Artist</a></div>
    <button data-testid="lyrics-button" data-active="true">Lyrics</button>
    <div style="--lyrics-color-background:black"><span>Lyrics unavailable</span></div>
    <div data-testid="playback-progressbar"><input type="range" min="0" max="10000" value="500"></div>
    <button data-testid="control-button-playpause" aria-label="Play">Play</button>`;
  async function patch(worker, helperOnline) {
    await worker.evaluate(async online => {
      globalThis.helperCalls = 0;
      if (online) await chrome.storage.local.set({ syncHelperKey: 'x'.repeat(32) });
      else await chrome.storage.local.remove('syncHelperKey');
      globalThis.fetch = async (url, options) => {
        const parsed = new URL(url);
        if (parsed.origin === 'http://127.0.0.1:43128') {
          globalThis.helperCalls++;
          if (!online) throw new Error('Helper is off during lifecycle replay');
          const input = JSON.parse(options.body);
          return new Response(JSON.stringify({ status: 'cached', track_key: input.track.key,
            timings: [{ text: 'first synthetic line', start: .1, end: 1, enabled: true },
              { text: 'second synthetic line', start: 1, end: 2, enabled: true }] }),
            { headers: { 'Content-Type': 'application/json' } });
        }
        if (parsed.hostname !== 'lrclib.net') throw new Error('Uncontrolled provider request');
        return new Response(JSON.stringify({ trackName: 'Test Song', artistName: 'Test Artist', duration: 10,
          plainLyrics: 'first synthetic line\nsecond synthetic line', syncedLyrics: null }),
          { headers: { 'Content-Type': 'application/json' } });
      };
    }, helperOnline);
  }
  async function player(context) {
    await context.route('https://open.spotify.com/**', route => route.fulfill({ contentType: 'text/html', body: fixture }));
    const page = await context.newPage(); await page.goto('https://open.spotify.com/');
    return page;
  }
  async function verify(page, worker) {
    await expect(page.locator('[aria-current="true"]')).toHaveText('first synthetic line');
    await expect(page.locator('[data-spotifixer-control="sync-status"]')).toHaveText('Estimated sync · saved locally.');
    expect(await worker.evaluate(async () => (await chrome.tabCapture.getCapturedTabs()).length)).toBe(0);
    expect(await worker.evaluate(async () => (await chrome.runtime.getContexts({ contextTypes: ['OFFSCREEN_DOCUMENT'] })).length)).toBe(0);
  }
  let context;
  const began = Date.now();
  try {
    context = await chromium.launchPersistentContext(path.join(state, 'profile'), options);
    let worker = context.serviceWorkers()[0] || await context.waitForEvent('serviceworker');
    const version = await worker.evaluate(() => chrome.runtime.getManifest().version);
    const extensionId = new URL(worker.url()).hostname;
    await patch(worker, true);
    let page = await player(context);
    await verify(page, worker);
    await expect.poll(() => worker.evaluate(async () => (await chrome.storage.local.get('syncTimingCacheV1')).syncTimingCacheV1?.entries?.length)).toBe(1);
    expect(await worker.evaluate(() => globalThis.helperCalls)).toBe(1);
    console.log('Initial real worker cache verified');
    const reloaded = context.waitForEvent('serviceworker', { timeout: 10000 }).catch(error => ({ error }));
    const devtools = await context.browser().newBrowserCDPSession();
    await devtools.send('Extensions.loadUnpacked', { path: root });
    worker = await reloaded;
    if (worker.error) throw worker.error;
    expect(new URL(worker.url()).hostname).toBe(extensionId);
    console.log('Replacement real worker observed');
    await patch(worker, false);
    await page.reload();
    await verify(page, worker);
    expect(await worker.evaluate(() => globalThis.helperCalls)).toBe(0);
    console.log('Extension reload cache verified');
    await context.close(); context = null;
    context = await chromium.launchPersistentContext(path.join(state, 'profile'), options);
    console.log('Persistent browser restarted');
    worker = context.serviceWorkers()[0] || await context.waitForEvent('serviceworker');
    expect(new URL(worker.url()).hostname).toBe(extensionId);
    expect(await worker.evaluate(() => chrome.runtime.getManifest().version)).toBe(version);
    await patch(worker, false);
    page = await player(context);
    await verify(page, worker);
    expect(await worker.evaluate(() => globalThis.helperCalls)).toBe(0);
    const storage = await worker.evaluate(() => chrome.storage.local.get(['syncHelperKey', 'syncTimingCacheV1']));
    expect(storage.syncHelperKey).toBeUndefined();
    expect(storage.syncTimingCacheV1.entries).toHaveLength(1);
    await page.screenshot({ path: path.join(state, 'restarted.png') });
    fs.writeFileSync(path.join(state, 'receipt.json'), JSON.stringify({ passed: true, version,
      mode: 'isolated Chromium with actual unpacked extension and persistent profile; synthetic provider/helper fixtures',
      actualExtensionReload: true, actualBrowserRestart: true, noHelperRequestsAfterReload: true,
      noKeyAfterReload: true, noCaptureOrOffscreen: true, elapsedSeconds: (Date.now()-began)/1000,
      at: new Date().toISOString() }, null, 2));
    console.log(`Extension lifecycle receipt: ${state}`);
  } finally { if (context) await context.close(); }
});
