const fs = require("node:fs");
const path = require("node:path");
const { spawn, spawnSync } = require("node:child_process");
const { test, expect, chromium } = require("@playwright/test");
const root = path.resolve(__dirname, "..");
const python = path.join(root, "experiments/lyrics-alignment/.venv/Scripts/python.exe");
const sample = path.join(root, "experiments/lyrics-alignment/input/csd/en017a");

test("real captured singing reaches local alignment and later-listen highlighting", async () => {
  test.skip(process.env.SPOTIFIXER_MODEL_E2E !== "1", "Opt-in installed local NUS/WSL model; writes ignored audio receipts.");
  test.setTimeout(600000);
  const receiptStamp = Date.now();
  const autoNext = process.env.SPOTIFIXER_QA_AUTONEXT === "1";
  const closeViewDuringCapture = process.env.SPOTIFIXER_QA_CLOSE_VIEW === "1";
  const lateLyrics = process.env.SPOTIFIXER_QA_LATE_LYRICS === "1";
  const trackTitle = lateLyrics ? 'Late shoulders' : 'Head shoulders';
  const trackHref = lateLyrics ? '/track/csd-fixture-late' : '/track/csd-fixture';
  let fixtureTrackTitle = 'Head shoulders', fixtureTrackHref = '/track/csd-fixture';
  let playbackStartedMs = null;
  const state = process.env.SPOTIFIXER_QA_STATE || path.join(root, "local_sync/.state", `qa-${Date.now()}`);
  const reusedCache = fs.existsSync(path.join(state, "cache")) && fs.readdirSync(path.join(state, "cache")).length > 0;
  fs.mkdirSync(state, { recursive: true });
  const helperLog = path.join(state, `helper-${receiptStamp}.log`);
  const log = fs.openSync(helperLog, "wx");
  const deadline = Number(process.env.SPOTIFIXER_WORK_DEADLINE || Date.now() / 1000 + 540);
  if (!Number.isFinite(deadline) || deadline <= Date.now() / 1000) throw new Error("Actual-model test deadline has expired");
  const acousticOutliers = process.env.SPOTIFIXER_QA_ACOUSTIC_OUTLIERS === "1";
  const runtime = process.env.SPOTIFIXER_QA_RUNTIME;
  const helperPython = process.env.SPOTIFIXER_QA_STDLIB === '1' ? spawnSync(python,
    ['-S','-c','import sys; print(sys._base_executable)'], { encoding: 'utf8', windowsHide: true }).stdout.trim() : python;
  const helper = spawn(helperPython, [...(process.env.SPOTIFIXER_QA_STDLIB === '1' ? ['-S'] : []),
    "-m", "local_sync.server", "--state", state, "--deadline", String(deadline),
    "--aligner", process.env.SPOTIFIXER_QA_ALIGNER || "auto", ...(acousticOutliers ? ["--acoustic-outliers"] : []),
    ...(runtime ? ['--runtime', runtime] : [])],
    { cwd: root, windowsHide: true, stdio: ["ignore", log, log] });
  const context = await chromium.launchPersistentContext("", { channel: "chromium", headless: true,
    ignoreDefaultArgs: ["--mute-audio"], args: [`--disable-extensions-except=${root}`, `--load-extension=${root}`,
      "--enable-unsafe-extension-debugging"] });
  let debugPlayer, debugPopup, debugWorker;
  try {
    await expect.poll(() => fs.readFileSync(helperLog, 'utf8').includes('Spotifixer local helper'), { timeout: 15000 }).toBe(true);
    await expect.poll(() => fs.existsSync(path.join(state, "helper-key.txt"))).toBe(true);
    const helperKey = fs.readFileSync(path.join(state, "helper-key.txt"), "utf8").trim();
    const lyrics = fs.readFileSync(path.join(sample, "lyrics.txt"), "utf8").trim();
    const worker = context.serviceWorkers()[0] || await context.waitForEvent("serviceworker");
    debugWorker = worker;
    const extensionId = new URL(worker.url()).hostname;
    await worker.evaluate(async ({ helperKey, lyrics, lateLyrics }) => {
      await chrome.storage.local.set({ syncHelperKey: helperKey });
      const realFetch = globalThis.fetch.bind(globalThis);
      let deliveredLate = false;
      globalThis.cacheLookupRequests = [];
      globalThis.fetch = async (url, options) => {
        const parsed = new URL(url);
        if (parsed.origin === 'http://127.0.0.1:43128') {
          const response = await realFetch(url, options);
          if (parsed.pathname === '/cache') {
            const request = JSON.parse(options.body);
            const state = await response.clone().json();
            cacheLookupRequests.push({ duration: request.track.duration, track: request.track.key,
              lines: request.lines.length, httpStatus: response.status, result: state.status });
          }
          return response;
        }
        const pathname = parsed.pathname;
        if (lateLyrics && !deliveredLate && pathname === '/lyric/102/CSD/Late+shoulders') {
          deliveredLate = true;
          await new Promise(resolve => setTimeout(resolve, 4000));
        }
        const html = pathname === "/serp.php" ? "<a href='/artist/CSD/1'>CSD</a>"
          : pathname === "/artist/CSD/1" ? "<a href='/lyric/101/CSD/Head+shoulders'>Head shoulders</a><a href='/lyric/102/CSD/Late+shoulders'>Late shoulders</a>"
          : `<pre id='lyric-body-text'>${lyrics}</pre>`;
        return new Response(html, { status: 200 });
      };
    }, { helperKey, lyrics, lateLyrics });
    const audioBytes = fs.readFileSync(path.join(sample, "audio.wav"));
    await context.route("https://open.spotify.com/fixture.wav", route => {
      const range = /^bytes=(\d+)-(\d*)$/.exec(route.request().headers().range || "");
      if (!range) return route.fulfill({ contentType: "audio/wav", headers: { "Accept-Ranges": "bytes" }, body: audioBytes });
      const start = Number(range[1]), end = Math.min(Number(range[2] || audioBytes.length - 1), audioBytes.length - 1);
      return route.fulfill({ status: 206, contentType: "audio/wav", headers: { "Accept-Ranges": "bytes",
        "Content-Range": `bytes ${start}-${end}/${audioBytes.length}` }, body: audioBytes.subarray(start, end + 1) });
    });
    await context.route("https://open.spotify.com/", route => route.fulfill({ contentType: "text/html", body: `<!doctype html><title>${fixtureTrackTitle} • CSD</title>
      <style>body{background:#121212;color:#eee;font:18px system-ui;margin:30px}div[style*="--lyrics-color-background"]{font-size:36px}button{font:inherit;margin:6px;padding:8px}</style>
      <div data-testid="context-item-info-title"><a href="${fixtureTrackHref}">${fixtureTrackTitle}</a></div>
      <div data-testid="context-item-info-subtitles"><a>CSD</a></div>
      <button data-testid="lyrics-button" data-active="true">Lyrics</button>
      <div style="--lyrics-color-background:black"><span>Lyrics unavailable</span></div>
      <span data-testid="playback-position">0:00</span>
      <div data-testid="playback-progressbar"><input type="range" min="0" max="1" step="5000" value="0"></div>
      <button id="toggle" data-testid="control-button-playpause" aria-label="Play">Play</button>
      <audio src="/fixture.wav" preload="auto"></audio><script>
      const audio=document.querySelector('audio'),button=document.querySelector('#toggle'),slider=document.querySelector('input');
      button.onclick=()=>audio.paused?audio.play():audio.pause();
      if (${JSON.stringify(autoNext)}) audio.addEventListener('ended',()=>{
        document.querySelector('[data-testid="context-item-info-title"] a').textContent='After';
        document.querySelector('[data-testid="context-item-info-title"] a').setAttribute('href','/track/after');
        audio.currentTime=0;audio.play();
      },{once:true});
      setInterval(()=>{if(Number.isFinite(audio.duration))slider.max=String(Math.round(audio.duration*1000));
      slider.setAttribute('value',String(Math.round(audio.currentTime*1000)));button.setAttribute('aria-label',audio.paused?'Play':'Pause');
      document.querySelector('[data-testid=playback-position]').textContent='0:'+String(Math.floor(audio.currentTime)).padStart(2,'0');},50);
      </script>` }));
    const player = await context.newPage();
    debugPlayer = player;
    await player.goto("https://open.spotify.com/");
    await expect(player.locator("[data-spotifixer]")).toContainText("Head shoulders");
    await expect.poll(() => player.locator("input").getAttribute("max")).not.toBe("1");
    const cdp = await context.browser().newBrowserCDPSession();
    const { targetInfos } = await cdp.send("Target.getTargets", { filter: [{ type: "tab", exclude: false }] });
    const target = targetInfos.find(target => target.url === player.url());
    await cdp.send("Extensions.triggerAction", { id: extensionId, targetId: target.targetId });
    // Headless Chrome does not expose the native toolbar popup as a Page.
    // Load its actual document and deliver a CDP user gesture while Spotify
    // remains the active tab; triggerAction above grants invocation to that tab.
    const popup = await context.newPage();
    debugPopup = popup;
    await popup.goto(`chrome-extension://${extensionId}/popup.html`);
    await player.bringToFront();
    const popupCDP = await context.newCDPSession(popup);
    if (!reusedCache) await popupCDP.send("Runtime.evaluate", { expression: "document.querySelector('#start-sync').click()", userGesture: true });
    await expect(popup.locator("#sync-status")).toContainText(reusedCache ? "Estimated sync" : "Learning", { timeout: 15000 });
    await player.bringToFront();
    await expect(player.locator('[aria-current="true"]')).toHaveCount(0);
    if (reusedCache && process.env.SPOTIFIXER_MEASURE_CACHED === "1") {
      await player.evaluate(() => {
        const audio = document.querySelector("audio"); audio.currentTime = 0;
        window.cachedPlaybackEvents = [];
        window.cachedPlaybackTimer = setInterval(() => {
          const selected = document.querySelector('[data-spotifixer] [aria-current="true"]');
          window.cachedPlaybackEvents.push({ position: audio.currentTime, wallMs: Date.now(),
            line_index: selected ? Number(selected.getAttribute("data-lyric-index")) : null });
        }, 50);
      });
      await player.locator("#toggle").click();
      await expect.poll(() => player.locator("audio").evaluate(audio => audio.ended), { timeout: 35000 }).toBe(true);
      const events = await player.evaluate(() => { clearInterval(window.cachedPlaybackTimer); return window.cachedPlaybackEvents; });
      const measurement = JSON.stringify({ mode: "50 ms sampled controlled-browser cached playback; not first-listen", events });
      fs.writeFileSync(path.join(state, `cached-playback-events-${receiptStamp}.json`), measurement);
      if (!fs.existsSync(path.join(state, "cached-playback-events.json"))) fs.writeFileSync(path.join(state, "cached-playback-events.json"), measurement);
    }
    if (reusedCache) {
      const cacheFile = path.join(state, 'cache', fs.readdirSync(path.join(state, 'cache'))[0]);
      const cache = JSON.parse(fs.readFileSync(cacheFile, 'utf8'));
      await player.locator('audio').evaluate((audio, second) => { audio.pause(); audio.currentTime = second; },
        (cache.segments[1].start + cache.segments[1].end) / 2);
      await expect(player.locator('[aria-current="true"]')).toHaveAttribute('data-lyric-index', '1');
      await expect(popup.locator('#sync-status')).toContainText('Recording is off');
      expect(await worker.evaluate(async () => (await chrome.tabCapture.getCapturedTabs()).some(tab => tab.status === 'active' || tab.status === 'pending'))).toBe(false);
      fs.writeFileSync(path.join(state, `browser-receipt-${receiptStamp}.json`), JSON.stringify({ passed: true, reusedCache: true,
        automaticCacheWithoutCapture: true, mode: 'controlled Chromium existing-cache replay; no new capture or inference',
        at: new Date().toISOString() }, null, 2));
      return;
    }
    if (!reusedCache) {
      if (lateLyrics) {
        // An explicitly started capture is already active on the previous
        // paused track. New metadata arrives before the four-second provider.
        await player.locator('[data-testid="context-item-info-title"] a').evaluate(link => {
          link.textContent = 'Late shoulders'; link.setAttribute('href', '/track/csd-fixture-late');
        });
        await expect(player.locator('[data-spotifixer] [data-lyric-index]')).toHaveCount(0);
        fixtureTrackTitle = trackTitle; fixtureTrackHref = trackHref;
      }
      playbackStartedMs = Date.now();
      await player.locator("#toggle").click();
      await expect(player.locator('[data-spotifixer-control="sync-status"]')).toContainText('Learning timestamps', { timeout: 10000 });
    }
    if (!reusedCache && !lateLyrics) {
      await player.waitForTimeout(2300);
      await player.locator("audio").evaluate(audio => audio.pause());
      await expect.poll(() => popup.evaluate(() => chrome.runtime.sendMessage({ type: "syncGetState" }).then(x => x.state?.status))).toBe("plain");
      expect(fs.existsSync(path.join(state, "cache"))).toBe(false);
      await player.locator("audio").evaluate(audio => { audio.currentTime = 0; });
      await player.locator("#toggle").click();
    }
    if (!reusedCache && closeViewDuringCapture) {
      await player.waitForTimeout(1500);
      await player.getByTestId('lyrics-button').evaluate(button => button.setAttribute('data-active', 'false'));
      await expect(player.locator('[data-spotifixer="lyrics"]')).toHaveCount(0);
      const recordedBefore = await popup.evaluate(() => chrome.runtime.sendMessage({ type: 'syncGetState' }).then(x => x.state?.recorded_seconds || 0));
      await expect.poll(() => popup.evaluate(() => chrome.runtime.sendMessage({ type: 'syncGetState' }).then(x => x.state?.recorded_seconds || 0))).toBeGreaterThan(recordedBefore);
      await player.getByTestId('lyrics-button').evaluate(button => button.setAttribute('data-active', 'true'));
      await expect(player.locator('[data-spotifixer="lyrics"]')).toContainText('Head shoulders');
    }
    if (!reusedCache) await expect.poll(async () => {
      const paths = fs.existsSync(path.join(state, "jobs")) ? fs.readdirSync(path.join(state, "jobs")) : [];
      return paths.some(name => fs.existsSync(path.join(state, "jobs", name, "capture.json")));
    }, { timeout: 60000, intervals: [500] }).toBe(true);
    if (!reusedCache) await expect.poll(() => {
      if (fs.existsSync(path.join(state, "cache")) && fs.readdirSync(path.join(state, "cache")).length) return "cached";
      const jobs = fs.readdirSync(path.join(state, "jobs"));
      if (jobs.some(job => fs.existsSync(path.join(state, "jobs", job, "failure.json")))) return "failed";
      return "aligning";
    }, { timeout: 480000, intervals: [3000] }).toBe("cached");
    // Replay uses the measured generated cache, with no reference timestamps.
    const cacheFile = path.join(state, "cache", fs.readdirSync(path.join(state, "cache"))[0]);
    const cache = JSON.parse(fs.readFileSync(cacheFile, "utf8"));
    if (acousticOutliers) expect(cache.model_profile).toBe('NUS acoustic outliers v1');
    if (autoNext) {
      await expect(player.getByTestId("context-item-info-title")).toHaveText("After");
      await player.evaluate(({ title, href }) => {
        document.querySelector('audio').pause();
        const link=document.querySelector('[data-testid="context-item-info-title"] a');
        link.textContent=title;link.setAttribute('href',href);
      }, { title: trackTitle, href: trackHref });
      await expect(player.locator('[data-spotifixer]')).toContainText('Head shoulders');
      await expect.poll(()=>popup.evaluate(()=>chrome.runtime.sendMessage({type:'syncGetState'}).then(x=>x.state?.status))).toBe('cached');
    }
    await player.locator("audio").evaluate((audio, position) => { audio.currentTime = position; }, (cache.segments[0].start + cache.segments[0].end) / 2);
    await player.waitForTimeout(1000);
    const debug = { state: await popup.evaluate(() => chrome.runtime.sendMessage({ type: "syncGetState" })),
      page: await player.evaluate(() => ({ hidden: document.hidden, position: document.querySelector("input").getAttribute("value"),
        audioTime: document.querySelector("audio").currentTime, seeking: document.querySelector("audio").seeking,
        duration: document.querySelector("input").getAttribute("max"), html: document.querySelector("[data-spotifixer]").outerHTML })) };
    fs.writeFileSync(path.join(state, `ui-debug-${receiptStamp}.json`), JSON.stringify(debug, null, 2));
    await expect(player.locator('[aria-current="true"]')).toHaveCount(1, { timeout: 10000 });
    await expect(player.locator('[data-spotifixer-control="sync-status"]')).toHaveText('Estimated sync · saved locally.');
    const second = cache.segments[1];
    await player.locator("audio").evaluate((audio, position) => { audio.pause(); audio.currentTime = position; }, (second.start + second.end) / 2);
    await expect(player.locator('[aria-current="true"]')).toHaveAttribute("data-lyric-index", "1");
    const screenshotPath = path.join(state, `cached-replay-${receiptStamp}.png`);
    await player.screenshot({ path: screenshotPath });
    if (!fs.existsSync(path.join(state, "cached-replay.png"))) fs.copyFileSync(screenshotPath, path.join(state, "cached-replay.png"));
    await player.waitForTimeout(300);
    await expect(player.locator('[aria-current="true"]')).toHaveAttribute("data-lyric-index", "1");
    await popupCDP.send("Runtime.evaluate", { expression: "document.querySelector('#stop-sync').click()", userGesture: true });
    await expect.poll(() => worker.evaluate(async () => (await chrome.tabCapture.getCapturedTabs()).some(tab => tab.status === "active" || tab.status === "pending"))).toBe(false);
    await expect(player.locator('[aria-current="true"]')).toHaveCount(0);
    await expect(popup.locator("#start-sync")).toBeEnabled();
    await popupCDP.send("Runtime.evaluate", { expression: "document.querySelector('#start-sync').click()", userGesture: true });
    await expect(popup.locator("#sync-status")).toContainText("Estimated sync", { timeout: 20000 });
    await expect(player.locator('[aria-current="true"]')).toHaveAttribute("data-lyric-index", "1");
    await popupCDP.send("Runtime.evaluate", { expression: "document.querySelector('#stop-sync').click()", userGesture: true });
    await expect.poll(() => worker.evaluate(async () => (await chrome.tabCapture.getCapturedTabs()).some(tab => tab.status === "active" || tab.status === "pending"))).toBe(false);
    // A new page loads the existing helper cache with no recording gesture.
    await player.reload();
    await expect(player.locator('[data-spotifixer]')).toContainText('Head shoulders');
    await player.locator("audio").evaluate((audio, position) => { audio.currentTime = position; }, (second.start + second.end) / 2);
    await expect(player.locator('[aria-current="true"]')).toHaveAttribute('data-lyric-index', '1');
    await expect(popup.locator('#sync-status')).toContainText('Recording is off');
    await expect(player.locator('[data-spotifixer-control="sync-status"]')).toHaveText('Estimated sync · saved locally.');
    expect(await worker.evaluate(async () => (await chrome.tabCapture.getCapturedTabs()).some(tab => tab.status === 'active' || tab.status === 'pending'))).toBe(false);
    // An uncached version can still start recording; helper failure releases it.
    await player.locator('[data-testid="context-item-info-title"] a').evaluate(link => link.setAttribute('href', '/track/uncached-version'));
    await expect(player.locator('[aria-current="true"]')).toHaveCount(0);
    await expect(popup.locator('#start-sync')).toBeEnabled();
    await popupCDP.send('Runtime.evaluate', { expression: "document.querySelector('#start-sync').click()", userGesture: true });
    await expect.poll(() => worker.evaluate(async () => (await chrome.tabCapture.getCapturedTabs()).some(tab => tab.status === 'active' || tab.status === 'pending'))).toBe(true);
    const helperExited = new Promise(resolve => helper.once('exit', resolve));
    helper.kill();
    await helperExited;
    await player.locator('[data-testid="context-item-info-title"] a').evaluate(link => link.setAttribute("href", "/track/another-version"));
    await expect(player.locator('[aria-current="true"]')).toHaveCount(0);
    await expect.poll(() => worker.evaluate(async () => (await chrome.tabCapture.getCapturedTabs()).some(tab => tab.status === "active" || tab.status === "pending")), { timeout: 10000 }).toBe(false);
    // The helper is now actually gone, and its key is removed from this test
    // profile. A page refresh still highlights using bounded extension storage.
    await worker.evaluate(async () => { await chrome.storage.local.remove('syncHelperKey'); });
    await player.reload();
    await expect(player.locator('[data-spotifixer="lyrics"]')).toContainText('Head shoulders');
    await player.locator('audio').evaluate((audio, position) => { audio.currentTime = position; }, (second.start + second.end) / 2);
    await expect(player.locator('[aria-current="true"]')).toHaveAttribute('data-lyric-index', '1');
    await expect(popup.locator('#sync-status')).toContainText('Recording is off');
    await expect(popup.locator('#start-sync')).toBeDisabled();
    expect(await worker.evaluate(async () => (await chrome.tabCapture.getCapturedTabs()).some(tab => tab.status === 'active' || tab.status === 'pending'))).toBe(false);
    let lateLyricsCapture = null;
    if (lateLyrics) {
      const jobs = fs.readdirSync(path.join(state, 'jobs')).map(name => path.join(state, 'jobs', name));
      const completed = jobs.find(directory => fs.existsSync(path.join(directory, 'capture.json')));
      const events = fs.readFileSync(path.join(completed, 'capture-events.jsonl'), 'utf8').trim().split('\n').map(JSON.parse);
      const capture = JSON.parse(fs.readFileSync(path.join(completed, 'capture.json'), 'utf8'));
      expect(events[0].wall_time * 1000 - playbackStartedMs).toBeGreaterThan(3000);
      expect(events[0].position).toBeLessThan(2);
      expect(capture.position_offset).toBeLessThanOrEqual(.75);
      expect(capture.samples / 16000).toBeGreaterThan(cache.track.duration - .75);
      lateLyricsCapture = { providerDelaySeconds: 4, firstUploadAfterPlaybackMs: events[0].wall_time * 1000 - playbackStartedMs,
        firstPacketPosition: events[0].position, offset: capture.position_offset, receivedSeconds: capture.samples / 16000 };
    }
    const receipt = JSON.stringify({ passed: true, reusedCache, automaticCacheWithoutCapture: true,
      modelProfile: cache.model_profile,
      standaloneRuntime: Boolean(runtime), sitePackagesDisabled: process.env.SPOTIFIXER_QA_STDLIB === '1',
      closeViewDuringCapture,
      lateLyricsCapture,
      extensionCacheWithoutHelperOrKey: true,
      aligner: process.env.SPOTIFIXER_QA_ALIGNER || "auto",
      mode: "controlled Chromium tab capture; CSD singing; actual local NUS alignment; cached replay",
      generatedCache: cacheFile, at: new Date().toISOString() }, null, 2);
    fs.writeFileSync(path.join(state, `browser-receipt-${receiptStamp}.json`), receipt);
    if (!fs.existsSync(path.join(state, "browser-receipt.json"))) fs.writeFileSync(path.join(state, "browser-receipt.json"), receipt);
    console.log(`Roundtrip receipt: ${state}`);
  } finally {
    try {
      const debug = { page: debugPlayer ? await debugPlayer.evaluate(() => ({ hidden: document.hidden,
        position: document.querySelector('input')?.getAttribute('value'), duration: document.querySelector('input')?.getAttribute('max'),
        current: document.querySelector('[data-lyric-index][aria-current="true"]')?.getAttribute('data-lyric-index') })) : null,
        state: debugPopup ? await debugPopup.evaluate(() => chrome.runtime.sendMessage({ type: 'syncGetState' })) : null,
        requests: debugWorker ? await debugWorker.evaluate(() => globalThis.cacheLookupRequests || []) : [] };
      fs.writeFileSync(path.join(state, `final-debug-${receiptStamp}.json`), JSON.stringify(debug, null, 2));
    } catch {}
    await context.close();
    helper.kill(); fs.closeSync(log);
    if (!fs.existsSync(path.join(state, 'helper.log'))) fs.copyFileSync(helperLog, path.join(state, 'helper.log'));
  }
});
