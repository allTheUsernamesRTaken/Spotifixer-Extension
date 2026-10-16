const path = require("node:path");
const { test, expect, chromium } = require("@playwright/test");

test("loads the manifest and exchanges real messages between content script and worker", async () => {
  const extensionPath = path.join(__dirname, "..");
  const context = await chromium.launchPersistentContext("", {
    channel: "chromium",
    headless: true,
    args: [`--disable-extensions-except=${extensionPath}`, `--load-extension=${extensionPath}`],
  });
  try {
    const worker = context.serviceWorkers()[0] || await context.waitForEvent("serviceworker");
    await worker.evaluate(() => {
      globalThis.fetchCalls = [];
      const pages = {
        "/serp.php": "<a href='/artist/Test-Artist/1'>Test Artist</a>",
        "/artist/Test-Artist/1": "<a href='/lyric/101/Test-Artist/First+Song'>First Song</a>",
        "/lyric/101/Test-Artist/First+Song": "<pre id='lyric-body-text'>Extension integration lyrics</pre>",
      };
      globalThis.fetch = async url => {
        globalThis.fetchCalls.push(url);
        return new Response(pages[new URL(url).pathname] || "", { status: 200 });
      };
    });
    await context.route("https://open.spotify.com/**", route => route.fulfill({
      contentType: "text/html",
      headers: { "Content-Security-Policy": "script-src 'none'; require-trusted-types-for 'script'" },
      body: `<!doctype html><html><head><title>First Song • Test Artist</title></head><body>
        <div data-testid="context-item-info-title"><a href="/track/first">First Song</a></div>
        <div data-testid="context-item-info-subtitles"><a>Test Artist</a></div>
        <button data-testid="lyrics-button" data-active="true">Lyrics</button>
        <div style="--lyrics-color-background:black"><span>Lyrics unavailable</span></div>
      </body></html>`,
    }));
    const page = await context.newPage();
    await page.goto("https://open.spotify.com/");
    await expect(page.locator("[data-spotifixer]")).toHaveText("Extension integration lyrics");
    expect(await worker.evaluate(() => globalThis.fetchCalls.length)).toBe(3);
  } finally {
    await context.close();
  }
});

test('provider sync is visible in the real popup and needs no helper key or audio document', async () => {
  const extensionPath = path.join(__dirname, '..');
  const context = await chromium.launchPersistentContext('', { channel: 'chromium', headless: true,
    args: [`--disable-extensions-except=${extensionPath}`, `--load-extension=${extensionPath}`] });
  try {
    const worker = context.serviceWorkers()[0] || await context.waitForEvent('serviceworker');
    const extensionId = new URL(worker.url()).hostname;
    await worker.evaluate(() => {
      globalThis.fetch = async () => new Response(JSON.stringify({ trackName: 'First Song', artistName: 'Test Artist',
        duration: 10, syncedLyrics: '[00:00.10]first line\n[00:01.00]second line\n[00:02.00]' }),
        { status: 200, headers: { 'Content-Type': 'application/json' } });
    });
    await context.route('https://open.spotify.com/**', route => route.fulfill({ contentType: 'text/html', body: `
      <div data-testid="context-item-info-title"><a href="/track/first">First Song</a></div>
      <div data-testid="context-item-info-subtitles"><a>Test Artist</a></div>
      <button data-testid="lyrics-button" data-active="true">Lyrics</button>
      <div data-testid="playback-progressbar"><input type="range" min="0" max="10000" value="500"></div>
      <button data-testid="control-button-playpause" aria-label="Play"></button>
      <div style="--lyrics-color-background:black"><span>Lyrics unavailable</span></div>` }));
    const player = await context.newPage(); await player.goto('https://open.spotify.com/');
    await expect(player.locator('[data-spotifixer-control="sync-status"]')).toHaveText('Synced lyrics from the provider.');
    const popup = await context.newPage(); await popup.goto(`chrome-extension://${extensionId}/popup.html`);
    await player.bringToFront();
    await expect(popup.locator('#sync-status')).toContainText('Synced lyrics are already available');
    await expect(popup.locator('#helper-key')).toHaveValue('');
    await expect(popup.locator('#start-sync')).toBeDisabled();
    expect(await worker.evaluate(async () => (await chrome.runtime.getContexts({ contextTypes: ['OFFSCREEN_DOCUMENT'] })).length)).toBe(0);
    expect(await worker.evaluate(async () => (await chrome.tabCapture.getCapturedTabs()).length)).toBe(0);
  } finally { await context.close(); }
});

test("current disabled-button layout fetches the real AZLyrics fallback", async () => {
  test.skip(process.env.SPOTIFIXER_PROVIDER_E2E !== "1", "Opt-in network check against AZLyrics");
  test.setTimeout(65000);
  const extensionPath = path.join(__dirname, "..");
  const context = await chromium.launchPersistentContext("", {
    channel: "chromium", headless: true,
    args: [`--disable-extensions-except=${extensionPath}`, `--load-extension=${extensionPath}`],
  });
  try {
    const worker = context.serviceWorkers()[0] || await context.waitForEvent("serviceworker");
    const version = await worker.evaluate(() => chrome.runtime.getManifest().version);
    context.on("requestfailed", request => console.log(JSON.stringify({ request: request.url(), failure: request.failure() })));
    worker.on("console", message => console.log(`worker ${message.type()}: ${message.text()}`));
    console.log(JSON.stringify(await worker.evaluate(() => chrome.permissions.contains({ origins: ["https://www.azlyrics.com/*"] }))));
    await worker.evaluate(() => {
      const request = globalThis.fetch.bind(globalThis);
      globalThis.providerChecks = [];
      globalThis.fetch = async (...args) => {
        // Force the earlier providers to miss, without network traffic, so this
        // check specifically exercises the user's requested AZLyrics fallback.
        const url = new URL(args[0]);
        if (url.hostname === "lrclib.net") return new Response("{}", { status: 404 });
        if (url.hostname === "www.lyrics.com") return new Response("<h3>Unavailable</h3>", { status: 200 });
        let response;
        try { response = await request(...args); }
        catch (error) { globalThis.providerChecks.push({ url: String(args[0]), error: error.message }); throw error; }
        const html = await response.clone().text();
        globalThis.providerChecks.push({ url: response.url, status: response.status, length: html.length,
          title: html.match(/<title>(.*?)<\/title>/s)?.[1],
          artistLinks: html.match(/href=['"]\/?artist\/[^'"<>]+['"]/g)?.slice(0, 3),
          hasLyrics: html.includes('id="lyric-body-text"') });
        return response;
      };
    });
    // Live-observed Spotify footer shape, with no native lyrics panel at all.
    // Spotify itself is a fixture here; the extension worker and AZLyrics are real.
    await context.route("https://open.spotify.com/**", route => route.fulfill({
      contentType: "text/html",
      body: `<!doctype html><html><head><title>Spotify</title></head><body>
        <div data-testid="context-item-info-title"><a href="/album/current">Fireflies</a></div>
        <div data-testid="context-item-info-subtitles"><a>Owl City</a></div>
        <button disabled data-testid="lyrics-button" data-active="false" aria-pressed="false">Lyrics</button>
        <div data-testid="playback-progressbar"><input type="range" max="228394" value="42220"></div>
        <div data-testid="playback-position">0:42</div>
        <button data-testid="control-button-playpause" aria-label="Play">Play</button>
      </body></html>`,
    }));
    const page = await context.newPage();
    await page.goto("https://open.spotify.com/");
    await page.getByRole("button", { name: "Show Spotifixer lyrics" }).click();
    const lyrics = page.locator('[data-spotifixer="lyrics"]');
    try {
      await expect(lyrics.locator("[data-lyric-index]").first()).toBeVisible({ timeout: 30000 });
    } finally {
      console.log(JSON.stringify(await worker.evaluate(() => globalThis.providerChecks)));
      console.log(await lyrics.textContent());
    }
    const lineCount = await lyrics.locator("[data-lyric-index]").count();
    expect(lineCount).toBeGreaterThan(10);
    const snapshot = await worker.evaluate(async () => {
      const [tab] = await chrome.tabs.query({ url: "https://open.spotify.com/*" });
      return chrome.tabs.sendMessage(tab.id, { type: "syncSnapshot" });
    });
    expect(JSON.parse(snapshot.track.key)[0]).toBe("/album/current");
    await expect(lyrics.locator('[aria-current="true"]')).toHaveCount(0);
    await expect(page.getByRole("link", { name: "Lyrics from AZLyrics" })).toBeVisible();
    console.log(JSON.stringify({ mode: "fixture Spotify / live AZLyrics fallback / real extension", version, lineCount }));
  } finally { await context.close(); }
});
