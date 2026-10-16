const path = require("node:path");
const { test, expect } = require("@playwright/test");

const script = path.join(__dirname, "..", "content.js");
const firstPath = "/lyric/101/Test-Artist/First+Song";
const secondPath = "/lyric/102/Test-Artist/Second+Song";
const output = "[data-spotifixer]";

async function setup(page, options = {}) {
  await page.setContent(`<!doctype html><html><head><title>First Song • Test Artist</title></head><body>
    <div data-testid="now-playing-widget">
      <div data-testid="context-item-info-title"><a href="/track/first">First Song</a></div>
      <div data-testid="context-item-info-subtitles"><span><a>Test Artist</a></span></div>
    </div>
    <button data-testid="lyrics-button" data-active="true">Lyrics</button>
    <main id="unrelated"></main>
    <div id="panel" style="--lyrics-color-background: black"><span id="placeholder">Lyrics aren't available.</span></div>
  </body></html>`);
  await page.evaluate(({ options, firstPath, secondPath }) => {
    if (options.active === false) document.querySelector("button").setAttribute("data-active", "false");
    if (options.panel === false) document.querySelector("#panel").remove();
    if (options.record) {
      const clock = document.createElement("div");
      clock.dataset.testid = "playback-progressbar";
      clock.innerHTML = '<input type="range" max="10000" value="0">';
      document.body.append(clock);
    }
    window.pages = {
      "/serp.php": `<a class="result" href='artist/Test-Artist/1'>Test Artist</a>`,
      "/artist/Test-Artist/1": `<a href='https://www.lyrics.com${firstPath}'>First Song</a>
        <a href='${secondPath}'>Second Song</a><a href='/lyric-lf/103/Test-Artist/Twenty-One'>Twenty-One</a>`,
      [firstPath]: `<pre class='lyrics' id='lyric-body-text'>First &amp; only\n<a href='/other'>Another line</a><br>Last line</pre>`,
      [secondPath]: `<pre id='lyric-body-text'>Second song lyrics</pre>`,
      "/lyric-lf/103/Test-Artist/Twenty-One": `<pre id='lyric-body-text'>Hyphenated title lyrics</pre>`,
      ...options.pages,
    };
    window.requests = [];
    window.azRequests = [];
    window.held = [];
    window.failures = options.failures || {};
    window.release = path => {
      const matching = window.held.filter(entry => entry.path === path);
      window.held = window.held.filter(entry => entry.path !== path);
      matching.forEach(entry => entry.finish());
    };
    window.chrome ||= {};
    window.chrome.runtime = {
      sendMessage(request, callback) {
        if (request.type === "fetchLyricsRecord") {
          queueMicrotask(() => callback({ success: true, record: options.record || null }));
          return;
        }
        if (new URL(request.url).hostname === "www.azlyrics.com") {
          window.azRequests.push(new URL(request.url).pathname);
          queueMicrotask(() => callback(options.azPage ? { success: true, html: options.azPage }
            : { success: false, error: "AZLyrics missing", retryable: false }));
          return;
        }
        const pathname = new URL(request.url).pathname;
        window.requests.push(pathname);
        const finish = () => {
          const failure = window.failures[pathname]?.shift();
          queueMicrotask(() => callback(failure || {
            success: true, html: window.pages[pathname] || "<html>No results</html>",
          }));
        };
        if (options.defer?.includes(pathname)) window.held.push({ path: pathname, finish });
        else finish();
      },
    };
    window.trackReads = 0;
    const query = document.querySelector.bind(document);
    document.querySelector = selector => {
      if (selector === '[data-testid="context-item-info-title"]') window.trackReads++;
      return query(selector);
    };
  }, { options, firstPath, secondPath });
  // setContent has already fired load: this also covers document_idle startup.
  await page.addScriptTag({ path: script });
}

async function changeTrack(page, title, id) {
  await page.evaluate(({ title, id }) => {
    const link = document.querySelector('[data-testid="context-item-info-title"] a');
    link.textContent = title;
    link.setAttribute("href", `/track/${id}`);
  }, { title, id });
}

test("starts after load and parses entities, relative links and line breaks", async ({ page }) => {
  await setup(page);
  await expect(page.locator(output)).toHaveText("First & only\nAnother line\nLast line");
  await expect(page.locator("#placeholder")).toBeHidden();
  expect(await page.evaluate(() => window.requests)).toHaveLength(3);
});

test("does not fetch while closed; attribute-only opening starts a lookup", async ({ page }) => {
  await page.clock.install();
  await setup(page, { active: false });
  await page.clock.runFor(300);
  expect(await page.evaluate(() => window.requests)).toEqual([]);
  await page.getByTestId("lyrics-button").evaluate(node => node.setAttribute("data-active", "true"));
  await page.clock.runFor(400);
  await expect(page.locator(output)).toContainText("First & only");
});

test("waits for late metadata and a late lyrics panel", async ({ page }) => {
  await setup(page, { panel: false });
  await page.evaluate(() => {
    document.title = "Spotify";
    document.querySelector('[data-testid="context-item-info-title"]').replaceChildren();
    document.querySelector('[data-testid="context-item-info-subtitles"]').replaceChildren();
  });
  await page.waitForTimeout(250);
  expect(await page.evaluate(() => window.requests)).toEqual([]);
  await page.evaluate(() => {
    document.querySelector('[data-testid="context-item-info-title"]').textContent = "First Song";
    document.querySelector('[data-testid="context-item-info-subtitles"]').innerHTML = "<a>Test Artist</a>";
    const panel = document.createElement("div");
    panel.style.setProperty("--lyrics-color-background", "black");
    panel.innerHTML = "<span>Lyrics unavailable</span>";
    document.body.append(panel);
  });
  await expect(page.locator(output)).toContainText("First & only");
});

test("late responses cannot overwrite the new track; artist lookups are reused", async ({ page }) => {
  await setup(page, { defer: [firstPath] });
  await expect.poll(() => page.evaluate(() => window.held.length)).toBe(1);
  await changeTrack(page, "Second Song", "second");
  await expect(page.locator(output)).toHaveText("Second song lyrics");
  await page.evaluate(path => window.release(path), firstPath);
  await page.waitForTimeout(250);
  await expect(page.locator(output)).toHaveText("Second song lyrics");
  expect(await page.evaluate(() => window.requests.filter(path => path === "/serp.php").length)).toBe(1);
});

test("switching tracks during artist lookup shares the pending lookup", async ({ page }) => {
  await setup(page, { defer: ["/serp.php"] });
  await expect.poll(() => page.evaluate(() => window.held.length)).toBe(1);
  await changeTrack(page, "Second Song", "second");
  await page.waitForTimeout(200);
  await page.evaluate(() => window.release("/serp.php"));
  await expect(page.locator(output)).toHaveText("Second song lyrics");
  expect(await page.evaluate(() => window.requests)).toEqual(["/serp.php", "/artist/Test-Artist/1", secondPath]);
});

test("closing during fetch restores Spotify's placeholder and reopens from cache", async ({ page }) => {
  await setup(page, { defer: [firstPath] });
  await expect.poll(() => page.evaluate(() => window.held.length)).toBe(1);
  await page.getByTestId("lyrics-button").evaluate(node => node.setAttribute("data-active", "false"));
  await expect(page.locator(output)).toHaveCount(0);
  await expect(page.locator("#placeholder")).toBeVisible();
  await page.evaluate(path => window.release(path), firstPath);
  await page.getByTestId("lyrics-button").evaluate(node => node.setAttribute("data-active", "true"));
  await expect(page.locator(output)).toContainText("First & only");
  expect(await page.evaluate(() => window.requests)).toHaveLength(3);
});

test("retries temporary failures with backoff, without a mutation-driven request loop", async ({ page }) => {
  await page.clock.install();
  await setup(page, { failures: { "/serp.php": [{ success: false, error: "HTTP 503", retryable: true }] } });
  await page.clock.runFor(400);
  await expect(page.locator(output)).toContainText("Retrying");
  expect(await page.evaluate(() => window.requests)).toHaveLength(1);
  await page.clock.runFor(2300);
  await expect(page.locator(output)).toContainText("First & only");
  expect(await page.evaluate(() => window.requests)).toHaveLength(4);
});

test("automatic retries stop after three attempts; reopening allows another attempt", async ({ page }) => {
  await page.clock.install();
  const failure = { success: false, error: "Offline", retryable: true };
  await setup(page, { failures: { "/serp.php": [failure, failure, failure] } });
  await page.clock.runFor(8500);
  await expect(page.locator(output)).toContainText("Lyrics unavailable");
  expect(await page.evaluate(() => window.requests)).toHaveLength(3);
  await page.clock.runFor(10000);
  expect(await page.evaluate(() => window.requests)).toHaveLength(3);
  await page.getByTestId("lyrics-button").evaluate(node => node.setAttribute("data-active", "false"));
  await page.clock.runFor(150);
  await page.getByTestId("lyrics-button").evaluate(node => node.setAttribute("data-active", "true"));
  await page.clock.runFor(400);
  await expect(page.locator(output)).toContainText("First & only");
});

test("native lyrics take priority, including when they arrive during a lookup", async ({ page }) => {
  await setup(page, { defer: [firstPath] });
  await expect.poll(() => page.evaluate(() => window.held.length)).toBe(1);
  await page.evaluate(() => {
    const native = document.createElement("div");
    native.dataset.testid = "fullscreen-lyric";
    native.textContent = "Spotify lyrics";
    document.querySelector("#panel").append(native);
  });
  await expect(page.locator(output)).toHaveCount(0);
  await page.evaluate(path => window.release(path), firstPath);
  await page.waitForTimeout(250);
  await expect(page.getByText("Spotify lyrics")).toBeVisible();
  await expect(page.locator(output)).toHaveCount(0);
});

test("restores output after Spotify replaces its panel without refetching", async ({ page }) => {
  await setup(page);
  await expect(page.locator(output)).toContainText("First & only");
  await page.locator("#panel").evaluate(panel => panel.replaceChildren(Object.assign(document.createElement("span"), {
    textContent: "Lyrics unavailable",
  })));
  await expect(page.locator(output)).toContainText("First & only");
  expect(await page.evaluate(() => window.requests)).toHaveLength(3);
});

test("foreign HTML is rendered only as text", async ({ page }) => {
  await setup(page, { pages: { [firstPath]: `<pre id="lyric-body-text">&lt;img src=x onerror=alert(1)&gt;<img src=x onerror="window.injected=true"><script>window.injected=true</script><a href="javascript:alert(1)">Safe words</a></pre>` } });
  await expect(page.locator(output)).toHaveText("<img src=x onerror=alert(1)>Safe words");
  await expect(page.locator(`${output} img, ${output} script, ${output} a`)).toHaveCount(0);
  expect(await page.evaluate(() => window.injected)).toBeUndefined();
});

test("title variants preserve hyphenated names and accept version suffixes", async ({ page }) => {
  await setup(page);
  await expect(page.locator(output)).toContainText("First & only");
  await changeTrack(page, "Twenty-One - Remastered", "hyphenated");
  await expect(page.locator(output)).toHaveText("Hyphenated title lyrics");
});

test("revisiting a successful track uses cached lyrics", async ({ page }) => {
  await setup(page);
  await expect(page.locator(output)).toContainText("First & only");
  await changeTrack(page, "Second Song", "second");
  await expect(page.locator(output)).toHaveText("Second song lyrics");
  await changeTrack(page, "First Song", "first");
  await expect(page.locator(output)).toContainText("First & only");
  expect(await page.evaluate(() => window.requests)).toHaveLength(4);
});

test("document title fallback detects changes without polling", async ({ page }) => {
  await setup(page, { active: false });
  await page.evaluate(() => {
    document.querySelector('[data-testid="context-item-info-title"]').remove();
    document.querySelector('[data-testid="context-item-info-subtitles"]').remove();
    document.querySelector("button").setAttribute("data-active", "true");
  });
  await expect(page.locator(output)).toContainText("First & only");
  await page.evaluate(() => { document.title = "Second Song • Test Artist"; });
  await expect(page.locator(output)).toHaveText("Second song lyrics");
});

test("an unparseable artist page can recover on reopening", async ({ page }) => {
  await setup(page, { pages: { "/artist/Test-Artist/1": "Temporary error page" } });
  await expect(page.locator(output)).toContainText("Lyrics unavailable");
  await page.evaluate(path => {
    window.pages["/artist/Test-Artist/1"] = `<a href='${path}'>First Song</a>`;
    document.querySelector("button").setAttribute("data-active", "false");
  }, firstPath);
  await expect(page.locator(output)).toHaveCount(0);
  await page.getByTestId("lyrics-button").evaluate(node => node.setAttribute("data-active", "true"));
  await expect(page.locator(output)).toContainText("First & only");
});

test("a pending retry survives temporary removal of Spotify's placeholder", async ({ page }) => {
  await page.clock.install();
  await setup(page, { failures: { "/serp.php": [{ success: false, error: "Offline", retryable: true }] } });
  await page.clock.runFor(400);
  await expect(page.locator(output)).toContainText("Retrying");
  await page.locator("#panel").evaluate(panel => panel.replaceChildren());
  await page.clock.runFor(200);
  await page.locator("#panel").evaluate(panel => panel.append(Object.assign(document.createElement("span"), {
    textContent: "Lyrics unavailable",
  })));
  await page.clock.runFor(400);
  await expect(page.locator(output)).toContainText("First & only");
});

test("unrelated mutations and elapsed idle time do not rescan the page", async ({ page }) => {
  await setup(page);
  await expect(page.locator(output)).toContainText("First & only");
  await page.clock.install();
  await page.clock.runFor(300);
  await page.evaluate(() => {
    window.trackReads = 0;
    for (let i = 0; i < 200; i++) {
      const node = document.createElement("div");
      node.textContent = `Unrelated ${i}`;
      document.querySelector("#unrelated").append(node);
    }
  });
  await page.clock.runFor(10000);
  expect(await page.evaluate(() => window.trackReads)).toBe(0);
  expect(await page.evaluate(() => window.requests)).toHaveLength(3);
});

test("disabled Spotify lyrics button has an independent accessible fallback", async ({ page }) => {
  await setup(page, { active: false, panel: false });
  await page.getByTestId("lyrics-button").evaluate(button => { button.disabled = true; });
  const toggle = page.getByRole("button", { name: "Show Spotifixer lyrics" });
  await expect(toggle).toBeVisible();
  expect(await page.evaluate(() => window.requests)).toEqual([]);
  await toggle.click();
  await expect(page.locator(output)).toContainText("First & only");
  await expect(toggle).toHaveAttribute("aria-expanded", "true");
  await expect(page.getByRole("heading", { name: "First Song" })).toBeVisible();
  // The original disabled control remains owned by Spotify.
  await expect(page.getByTestId("lyrics-button")).toBeDisabled();
  await page.getByRole("button", { name: "Close Spotifixer lyrics" }).press("Escape");
  await expect(page.locator(output)).toHaveCount(0);
  await expect(toggle).toBeFocused();
  await toggle.click();
  await expect(page.locator(output)).toContainText("First & only");
  expect(await page.evaluate(() => window.requests)).toHaveLength(3);
});

test("fallback follows album-linked tracks and survives replacement of the footer", async ({ page }) => {
  await setup(page, { active: false, panel: false });
  await page.evaluate(() => {
    document.querySelector('[data-testid="lyrics-button"]').disabled = true;
    document.querySelector('[data-testid="context-item-info-title"] a').setAttribute("href", "/album/current");
    window.SpotifixerSync = { attach(track) { window.attachedTrack = track; } };
  });
  await page.getByRole("button", { name: "Show Spotifixer lyrics" }).click();
  await expect(page.locator(output)).toContainText("First & only");
  expect(JSON.parse(await page.evaluate(() => window.attachedTrack.key))[0]).toBe("/album/current");
  await page.getByTestId("lyrics-button").evaluate(button => button.replaceWith(button.cloneNode(true)));
  await expect(page.getByRole("button", { name: "Show Spotifixer lyrics" })).toHaveCount(1);
  await changeTrack(page, "Second Song", "second");
  await expect(page.locator(output)).toHaveText("Second song lyrics");
  await expect(page.getByRole("heading", { name: "Second Song" })).toBeVisible();
  await page.getByTestId("lyrics-button").evaluate(button => { button.disabled = false; });
  await expect(page.locator(output)).toHaveText("Second song lyrics");
  await expect(page.getByRole("button", { name: "Show Spotifixer lyrics" })).toHaveCount(1);
  await page.getByRole('button', { name: 'Close Spotifixer lyrics' }).click();
  await expect(page.locator(output)).toHaveCount(0);
});

test('native lyrics keep priority while a separate Spotifixer view remains available by choice', async ({ page }) => {
  await setup(page);
  await page.evaluate(() => {
    const native = document.createElement('div'); native.dataset.testid = 'fullscreen-lyric';
    native.textContent = 'Native plain line'; document.querySelector('#panel').replaceChildren(native);
  });
  const toggle = page.getByRole('button', { name: 'Show Spotifixer lyrics' });
  await expect(toggle).toBeVisible();
  expect(await page.evaluate(() => window.requests)).toEqual([]);
  await expect(page.getByTestId('fullscreen-lyric')).toHaveText('Native plain line');
  await toggle.click();
  await expect(page.locator(output)).toContainText('First & only');
  await expect(page.getByTestId('fullscreen-lyric')).toHaveText('Native plain line');
});

test("closing fallback during lookup keeps late lyrics hidden and reuses them", async ({ page }) => {
  await setup(page, { active: false, panel: false, defer: [firstPath] });
  await page.getByTestId("lyrics-button").evaluate(button => { button.disabled = true; });
  await page.getByRole("button", { name: "Show Spotifixer lyrics" }).click();
  await expect.poll(() => page.evaluate(() => window.held.length)).toBe(1);
  await page.getByRole("button", { name: "Close Spotifixer lyrics" }).click();
  await page.evaluate(path => window.release(path), firstPath);
  await expect(page.locator(output)).toHaveCount(0);
  await page.getByRole("button", { name: "Show Spotifixer lyrics" }).click();
  await expect(page.locator(output)).toContainText("First & only");
  expect(await page.evaluate(() => window.requests)).toHaveLength(3);
});

test("provider timestamps preserve offsets, repeated lines and instrumental gaps", async ({ page }) => {
  await setup(page, { active: false, record: { plainLyrics: "unused", syncedLyrics:
    "[ar:Artist]\n[offset:100]\n[00:01.00][00:05.00]first\n[00:03.00]\n[00:07.00]second\n[00:09.00]" } });
  await page.evaluate(() => { window.SpotifixerSync = { attach(track) { window.timedTrack = track; } }; });
  await page.getByTestId("lyrics-button").evaluate(button => button.setAttribute("data-active", "true"));
  await expect(page.locator(output)).toHaveText("first\nfirst\nsecond");
  expect(await page.evaluate(() => window.timedTrack.timings)).toEqual([
    { text: "first", start: .9, end: 2.9, enabled: true },
    { text: "first", start: 4.9, end: 6.9, enabled: true },
    { text: "second", start: 6.9, end: 8.9, enabled: true },
  ]);
  expect(await page.evaluate(() => window.requests)).toEqual([]);
});

test("malformed or ambiguous provider timestamps retain plain lyrics", async ({ page }) => {
  await setup(page, { record: { plainLyrics: "plain words", syncedLyrics: "[00:01.0]one\n[00:01.0]ambiguous" } });
  await expect(page.locator(output)).toHaveText("plain words");
  expect(await page.evaluate(() => window.requests)).toEqual([]);
});

test("AZLyrics fallback parses only its matching lyric block as plain text", async ({ page }) => {
  await setup(page, { pages: { [firstPath]: "<h3>Lyrics currently unavailable</h3>" }, azPage: `
    <h1>"First Song" lyrics</h1><div><div class="lyricsh"><h2>Test Artist Lyrics</h2></div>
    <div class="ad">Advertisement</div><b>"First Song"</b>
    <div><!-- Usage of azlyrics.com content by any third-party lyrics provider is prohibited -->
    First &amp; only<br>Another line<script>window.azInjected=true</script><iframe src="about:blank"></iframe></div>
    <div>Writer credits</div></div>` });
  await expect(page.locator(output)).toHaveText("First & only\nAnother line");
  expect(await page.evaluate(() => window.azRequests)).toEqual(["/lyrics/testartist/firstsong.html"]);
  expect(await page.evaluate(() => window.azInjected)).toBeUndefined();
  await expect(page.locator(`${output} script, ${output} iframe`)).toHaveCount(0);
});

test("AZLyrics slug collisions and missing lyric blocks cannot supply unrelated text", async ({ page }) => {
  await setup(page, { pages: { [firstPath]: "<h3>Unavailable</h3>" }, azPage: `
    <h1>"First Song" lyrics</h1><div><div class="lyricsh"><h2>Other Artist Lyrics</h2></div>
    <div><!-- Usage of azlyrics.com content by any third-party lyrics provider is prohibited -->Wrong words</div></div>` });
  await expect(page.locator(output)).toContainText("Lyrics unavailable");
  await expect(page.locator(output)).not.toContainText("Wrong words");
});
