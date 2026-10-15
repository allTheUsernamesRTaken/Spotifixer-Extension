const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { pathToFileURL } = require("node:url");
const { test, expect, chromium } = require("@playwright/test");
const { startServer } = require("../experiments/streaming-input/harness.cjs");
const lab = path.join(__dirname, "../experiments/streaming-input");

async function captureReady(worker) {
  // A discovered service worker may still be evaluating its startup script.
  await expect.poll(() => worker.evaluate(() => chrome.action.onClicked.hasListeners())).toBe(true);
}

async function captureSummary(worker) {
  const state = await worker.evaluate(async () => chrome.storage.local.get(["capture", "captureError"]));
  if (state.captureError) throw new Error(`Tab capture failed: ${state.captureError}`);
  return state.capture;
}

test("Spotify song position ignores a looping video and range step rounding", async ({ page }) => {
  await page.route("https://open.spotify.com/**", route => route.fulfill({ contentType: "text/html", body: `
    <video></video><span data-testid="playback-position">3:03</span>
    <div data-testid="playback-progressbar"><input type="range" min="0" max="215797" step="5000" value="183061"></div>
    <button data-testid="control-button-playpause" aria-label="Pause"></button>` }));
  await page.goto("https://open.spotify.com/");
  await page.addScriptTag({ content: fs.readFileSync(path.join(lab, "extension/playback-clock.js"), "utf8") });
  expect(await page.locator("input").inputValue()).toBe("185000");
  expect(await page.evaluate(() => playbackSnapshot())).toMatchObject({
    positionSource: "spotify-progress-slider", positionSeconds: 183.061, paused: false,
    mediaElement: { tag: "VIDEO", positionSeconds: 0 },
  });
  await page.locator("input").evaluate(input => input.removeAttribute("value"));
  expect(await page.evaluate(() => playbackSnapshot())).toMatchObject({ positionSource: "spotify-dom-seconds", positionSeconds: 183 });
  await page.locator("[data-testid=playback-position]").evaluate(element => element.remove());
  expect(await page.evaluate(() => playbackSnapshot())).toMatchObject({ positionSource: "unavailable", positionSeconds: null });
});

test("animated Spotify clock uses received endpoints without one-second jumps", async ({ page }) => {
  await page.clock.install({ time: new Date("2026-10-15T19:00:00Z") });
  await page.route("https://open.spotify.com/**", route => route.fulfill({ contentType: "text/html", body: `
    <div data-testid="context-item-info-title"><a href="/track/a">A</a></div>
    <span data-testid="playback-position">0:10</span>
    <div data-testid="playback-progressbar"><input type="range" max="20000" value="11045">
      <div data-testid="progress-bar" style="--progress-bar-duration:1000ms"></div></div>
    <button data-testid="control-button-playpause" aria-label="Pause"></button>` }));
  await page.goto("https://open.spotify.com/");
  await page.addScriptTag({ path: path.join(__dirname, "../playback-clock.js") });
  expect((await page.evaluate(() => playbackSnapshot())).positionSeconds).toBeCloseTo(10.045, 3);
  await page.clock.runFor(500);
  expect((await page.evaluate(() => playbackSnapshot())).positionSeconds).toBeCloseTo(10.545, 2);
  await page.clock.runFor(500);
  await page.locator("input").evaluate(input => input.setAttribute("value", "12045"));
  await page.locator("span").evaluate(span => span.textContent = "0:11");
  expect((await page.evaluate(() => playbackSnapshot())).positionSeconds).toBeCloseTo(11.045, 3);
  await page.locator("button").evaluate(button => button.setAttribute("aria-label", "Play"));
  expect((await page.evaluate(() => playbackSnapshot())).positionSeconds).toBeCloseTo(12.045, 3);
  await page.clock.runFor(5000);
  expect((await page.evaluate(() => playbackSnapshot())).positionSeconds).toBeCloseTo(12.045, 3);
  await page.locator("button").evaluate(button => button.setAttribute("aria-label", "Pause"));
  expect((await page.evaluate(() => playbackSnapshot())).positionSeconds).toBeCloseTo(12.045, 3);
  await page.clock.runFor(250);
  expect((await page.evaluate(() => playbackSnapshot())).positionSeconds).toBeCloseTo(12.295, 2);
  await page.clock.runFor(2000);
  expect((await page.evaluate(() => playbackSnapshot())).positionSource).toBe("unavailable");
});

test("production worklet flushes the received partial tail once and respects track epochs", async () => {
  let Processor;
  const messages = [];
  const scope = vm.createContext({
    AudioWorkletProcessor: class { constructor() { this.port = { postMessage: item => messages.push(item) }; } },
    registerProcessor: (name, value) => { Processor = value; },
  });
  vm.runInContext(fs.readFileSync(path.join(__dirname, "../sync-pcm-worklet.js"), "utf8"), scope);
  const processor = new Processor();
  const input = new Float32Array(128).fill(.25);
  processor.port.onmessage({ data: { type: "reset", epoch: 3 } });
  for (let i = 0; i < 128; i++) processor.process([[input]]);
  processor.port.onmessage({ data: { type: "flush", requestId: "end" } });
  expect(messages).toHaveLength(2);
  expect(messages[0].epoch).toBe(3);
  expect(new Int16Array(messages[0].pcm)).toHaveLength(16000);
  expect(new Int16Array(messages[1].pcm)).toHaveLength(384);
  expect(new Int16Array(messages[1].pcm)[0]).toBe(8192);
  expect(messages[1].flushed).toBe("end");
  processor.port.onmessage({ data: { type: "flush", requestId: "again" } });
  expect(messages[2].pcm.byteLength).toBe(0);
  processor.process([[input]]);
  processor.port.onmessage({ data: { type: "reset", epoch: 4 } });
  processor.port.onmessage({ data: { type: "flush", requestId: "new" } });
  expect(messages[3]).toMatchObject({ epoch: 4, flushed: "new" });
  expect(messages[3].pcm.byteLength).toBe(0);
});

test("worklet packets preserve received PCM and flush a partial final chunk", async () => {
  let Processor; const messages = [];
  const scope = vm.createContext({ sampleRate: 16000, currentFrame: 0, currentTime: 0,
    AudioWorkletProcessor: class { constructor() { this.port = { postMessage: item => messages.push(item) }; } },
    registerProcessor: (name, value) => { Processor = value; } });
  vm.runInContext(fs.readFileSync(path.join(lab, "extension/pcm-worklet.js"), "utf8"), scope);
  const processor = new Processor({ processorOptions: { maxSamples: 20000 } });
  const input = new Float32Array(128).fill(0.25);
  for (let frame = 0; frame < 20000; frame += 128) { scope.currentFrame = frame; processor.process([[input]]); }
  expect(messages.map(item => item.type)).toEqual(["chunk", "chunk", "complete"]);
  expect(messages[0].endSample).toBe(16000);
  expect(messages[1].startSample).toBe(16000);
  expect(messages[1].endSample).toBe(20000);
  expect(messages[1].contextEndSeconds).toBe(1.25);
  expect(messages[0].rms).toBe(0.25);
  expect(new Int16Array(messages[1].pcm)[0]).toBe(8192);
});

test("receiver withholds gaps, ignores duplicates and bounds queued audio", async () => {
  const { StreamLedger } = await import(pathToFileURL(path.join(lab, "stream-ledger.mjs")).href);
  const packet = sequence => ({ sequence, startSample: sequence * 16, endSample: (sequence + 1) * 16, sampleRate: 16000, pcm: new ArrayBuffer(32) });
  const received = []; const ledger = new StreamLedger({ maxPending: 1, onCommit: item => received.push(item.sequence) });
  ledger.accept(packet(1)); expect(ledger.committedSamples).toBe(0);
  expect(() => ledger.accept(packet(2))).toThrow("buffer is full");
  ledger.accept(packet(0)); expect(received).toEqual([0, 1]);
  ledger.accept(packet(0)); expect(ledger.duplicates).toBe(1);
  expect(() => ledger.accept({ ...packet(2), startSample: 30 })).toThrow("Invalid PCM");
});

test("real tab capture automatically stops at 30 seconds and releases capture", async () => {
  test.setTimeout(60000);
  const { server, url } = await startServer();
  const context = await chromium.launchPersistentContext("", { channel: "chromium", headless: true,
    ignoreDefaultArgs: ["--mute-audio"],
    args: [`--disable-extensions-except=${path.join(lab, "extension")}`, `--load-extension=${path.join(lab, "extension")}`,
      "--enable-unsafe-extension-debugging"] });
  try {
    const worker = context.serviceWorkers()[0] || await context.waitForEvent("serviceworker");
    await captureReady(worker);
    const extensionId = new URL(worker.url()).hostname;
    const player = await context.newPage();
    await player.goto(url);
    await player.locator("audio").evaluate(audio => { audio.loop = true; });
    await player.getByRole("button", { name: "Play", exact: true }).click();
    const browserCDP = await context.browser().newBrowserCDPSession();
    const { targetInfos } = await browserCDP.send("Target.getTargets", { filter: [{ type: "tab", exclude: false }] });
    const targetInfo = targetInfos.find(target => target.url === player.url());
    await browserCDP.send("Extensions.triggerAction", { id: extensionId, targetId: targetInfo.targetId });
    const readSummary = () => captureSummary(worker);
    await expect.poll(readSummary).toMatchObject({ status: "recording" });
    const recording = await readSummary();
    await expect.poll(readSummary, { timeout: 40000, intervals: [500] }).toMatchObject({ status: "complete" });
    const summary = await readSummary();
    expect(summary.durationSeconds).toBe(30);
    expect(summary.chunks).toBe(30);
    expect(summary.finishedWallMs - recording.startedWallMs).toBeLessThan(35000);
    await expect.poll(() => worker.evaluate(async () => {
      const tabs = await chrome.tabCapture.getCapturedTabs();
      return tabs.some(tab => tab.status === "active" || tab.status === "pending");
    })).toBe(false);
    await expect.poll(() => worker.evaluate(async () =>
      (await chrome.runtime.sendMessage({ target: "offscreen", type: "status" })).active)).toBe(false);
    const reportPage = context.pages().find(page => page.url().endsWith("lab.html"));
    await expect(reportPage.getByRole("heading", { name: "Recording complete", exact: true })).toBeVisible();
    await expect(reportPage.locator("#detail")).toContainText("30.0 seconds saved. Audio detected.");
    await expect(reportPage.getByRole("button", { name: "Stop recording" })).toBeDisabled();
    await expect(reportPage.getByRole("button", { name: "Save WAV", exact: true })).toBeEnabled();
    await expect(reportPage.getByRole("button", { name: "Save timing report" })).toBeEnabled();
    const out = path.join(lab, "results"); fs.mkdirSync(out, { recursive: true });
    fs.writeFileSync(path.join(out, "automatic-stop.json"), JSON.stringify({ summary, captureReleased: true }, null, 2));
    await reportPage.screenshot({ path: path.join(out, "automatic-stop.png"), fullPage: true });
  } finally { await context.close(); await new Promise(resolve => server.close(resolve)); }
});

test("real tab capture receives audio and records pause/seek snapshots", async () => {
  test.setTimeout(70000);
  const { server, url } = await startServer();
  const context = await chromium.launchPersistentContext("", { channel: "chromium", headless: true,
    ignoreDefaultArgs: ["--mute-audio"],
    args: [`--disable-extensions-except=${path.join(lab, "extension")}`, `--load-extension=${path.join(lab, "extension")}`,
      "--enable-unsafe-extension-debugging"] });
  try {
    const worker = context.serviceWorkers()[0] || await context.waitForEvent("serviceworker");
    await captureReady(worker);
    const extensionId = new URL(worker.url()).hostname;
    const player = await context.newPage(); await player.goto(url); await player.getByRole("button", { name: "Play", exact: true }).click();
    // Invoke Chrome's actual toolbar action in this disposable test profile.
    // CDP key events do not trigger browser-level extension accelerators.
    const browserCDP = await context.browser().newBrowserCDPSession();
    const { targetInfos } = await browserCDP.send("Target.getTargets", { filter: [{ type: "tab", exclude: false }] });
    const targetInfo = targetInfos.find(target => target.url === player.url());
    if (!targetInfo) throw new Error("Player tab target missing: " + JSON.stringify(targetInfos));
    await browserCDP.send("Extensions.triggerAction", { id: extensionId, targetId: targetInfo.targetId });
    await expect.poll(() => captureSummary(worker)).toMatchObject({ status: "recording" });
    await expect.poll(async () => worker.evaluate(async () => (await chrome.storage.local.get("capture")).capture?.chunks)).toBeGreaterThanOrEqual(2);
    await player.getByRole("button", { name: "Pause", exact: true }).click();
    await expect.poll(async () => worker.evaluate(async () => (await chrome.storage.local.get("capture")).capture?.chunks)).toBeGreaterThanOrEqual(4);
    await player.getByRole("button", { name: "Seek to 12 seconds" }).click();
    await expect.poll(() => player.locator("audio").evaluate(audio => audio.seeking)).toBe(false);
    await player.getByRole("button", { name: "Play", exact: true }).click();
    await expect.poll(() => player.locator("audio").evaluate(audio => audio.paused)).toBe(false);
    await expect.poll(async () => worker.evaluate(async () => (await chrome.storage.local.get("capture")).capture?.chunks)).toBeGreaterThanOrEqual(6);
    const reportPage = context.pages().find(page => page.url().endsWith("lab.html")) || await context.newPage();
    await reportPage.goto(`chrome-extension://${extensionId}/lab.html`);
    await reportPage.getByRole("button", { name: "Stop recording" }).click();
    await expect(reportPage.getByRole("heading", { name: "Recording complete", exact: true })).toBeVisible();
    const result = await reportPage.evaluate(async () => {
      const { readCapture, wavBytes } = await import("./store.mjs"); const capture = await readCapture();
      return { report: { ...capture, chunks: capture.chunks.map(({ pcm, ...chunk }) => chunk) }, wav: Array.from(wavBytes(capture.chunks)) };
    });
    expect(result.report.chunks.some(chunk => chunk.rms > 0.05)).toBe(true);
    expect(result.report.chunks.some(chunk => chunk.rms < 0.001)).toBe(true);
    expect(result.report.snapshots.some(item => item.paused)).toBe(true);
    expect(result.report.snapshots.some(item => item.positionSeconds >= 12)).toBe(true);
    const { replay } = await import(pathToFileURL(path.join(lab, "replay.mjs")).href);
    const replayResults = ["ordered", "reordered", "duplicate"].map(profile => replay(result.report, Buffer.from(result.wav), profile));
    const out = path.join(lab, "results"); fs.mkdirSync(out, { recursive: true });
    fs.writeFileSync(path.join(out, "controlled-capture.json"), JSON.stringify(result.report, null, 2));
    fs.writeFileSync(path.join(out, "controlled-capture.wav"), Buffer.from(result.wav));
    fs.writeFileSync(path.join(out, "controlled-replay.json"), JSON.stringify(replayResults, null, 2));
    await reportPage.screenshot({ path: path.join(out, "controlled-lab.png"), fullPage: true });
  } finally { await context.close(); await new Promise(resolve => server.close(resolve)); }
});
