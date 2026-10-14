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
