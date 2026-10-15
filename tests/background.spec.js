const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { test, expect } = require("@playwright/test");

const source = fs.readFileSync(path.join(__dirname, "..", "background.js"), "utf8");
const url = "https://www.lyrics.com/serp.php?st=Test&qtype=2";
const sender = { id: "test-extension", url: "https://open.spotify.com/" };

function worker(fetch, overrides = {}, storage) {
  let listener;
  const context = vm.createContext({
    URL, AbortController, setTimeout, clearTimeout, fetch,
    chrome: { storage, runtime: { id: sender.id, onMessage: { addListener: fn => { listener = fn; } } } },
    ...overrides,
  });
  vm.runInContext(source, context);
  return {
    send: (target = url, from = sender) => new Promise(resolve => listener({ type: "fetchLyricsPage", url: target }, from, resolve)),
    record: (track = { title: "First", artist: "Artist", duration: 120 }, from = sender) =>
      new Promise(resolve => listener({ type: "fetchLyricsRecord", track }, from, resolve)),
    listener,
  };
}

function response(html = "<html>Lyrics</html>") {
  return { ok: true, url, text: async () => html };
}

test("concurrent requests share one fetch", async () => {
  let calls = 0;
  let complete;
  const pending = new Promise(resolve => { complete = resolve; });
  const background = worker(() => { calls++; return pending; });
  const first = background.send();
  const second = background.send();
  expect(calls).toBe(1);
  complete(response());
  expect(await first).toEqual({ success: true, html: "<html>Lyrics</html>" });
  expect(await second).toEqual(await first);
  expect(calls).toBe(1);
});

test("HTTP failures are surfaced and never cached", async () => {
  let calls = 0;
  const background = worker(async () => {
    calls++;
    return calls === 1 ? { ok: false, status: 503 } : response();
  });
  expect(await background.send()).toEqual({ success: false, error: "Lyrics.com returned HTTP 503", retryable: true });
  expect((await background.send()).success).toBe(true);
  expect(calls).toBe(2);
});

test("404 responses are not automatically retryable", async () => {
  const background = worker(async () => ({ ok: false, status: 404 }));
  expect((await background.send()).retryable).toBe(false);
});

test("rejects unrelated hosts, credentials, routes, schemes and message senders before fetch", async () => {
  let calls = 0;
  const background = worker(async () => { calls++; return response(); });
  for (const target of ["https://example.com/", "https://www.lyrics.com.evil.test/serp.php", "http://www.lyrics.com/serp.php", "https://user:pass@www.lyrics.com/serp.php", "https://www.lyrics.com/account", "not a URL"]) {
    expect((await background.send(target)).success).toBe(false);
  }
  expect((await background.send(url, { ...sender, id: "other-extension" })).success).toBe(false);
  expect((await background.send(url, { ...sender, url: "https://example.com/" })).success).toBe(false);
  expect(calls).toBe(0);
});

test("rejects responses redirected outside the lyrics provider", async () => {
  const background = worker(async () => ({ ...response(), url: "https://example.com/serp.php" }));
  expect((await background.send()).success).toBe(false);
});

test("hung fetches time out and can be retried", async () => {
  let abort;
  const background = worker((target, { signal }) => new Promise((resolve, reject) => {
    signal.addEventListener("abort", () => reject(Object.assign(new Error("Aborted"), { name: "AbortError" })));
  }), { setTimeout: fn => { abort = fn; return 1; }, clearTimeout: () => {} });
  const pending = background.send();
  abort();
  expect(await pending).toEqual({ success: false, error: "Lyrics request timed out", retryable: true });
  const retry = background.send();
  abort();
  expect((await retry).error).toContain("timed out");
});

test("HTTP 200 error pages do not poison later attempts", async () => {
  let calls = 0;
  const background = worker(async () => response(++calls === 1 ? "Temporary error page" : "Valid lyrics"));
  expect((await background.send()).html).toBe("Temporary error page");
  expect((await background.send()).html).toBe("Valid lyrics");
  expect(calls).toBe(2);
});

test("unrelated extension messages are ignored", async () => {
  const background = worker(() => { throw new Error("Unexpected fetch"); });
  expect(background.listener({ type: "other" }, sender, () => { throw new Error("Unexpected response"); })).toBeUndefined();
});

function recordResponse(record, status = 200, extraHeaders = {}) {
  const headers = { "Content-Type": "application/json", ...extraHeaders };
  return { ok: status === 200, status, headers: { get: key => headers[key] || null }, text: async () => JSON.stringify(record) };
}

test("structured lookup identifies the client and checks title, artist and duration", async () => {
  const requests = [];
  let record = { id: 10, trackName: "First", artistName: "Artist", duration: 120, plainLyrics: "plain", syncedLyrics: null };
  const background = worker(async (url, options) => { requests.push({ url, options }); return recordResponse(record); });
  expect((await background.record()).record.plainLyrics).toBe("plain");
  expect(new URL(requests[0].url).origin).toBe("https://lrclib.net");
  expect(requests[0].options.headers["Lrclib-Client"]).toContain("Spotifixer/");
  expect(requests[0].options.credentials).toBe("omit");
  expect(requests[0].options.redirect).toBe("error");
  record = { ...record, duration: 125 };
  expect((await background.record()).record).toBeNull();
  record = { ...record, duration: 120, artistName: "Different artist" };
  expect((await background.record()).record).toBeNull();
});

test("structured requests reject incomplete metadata and foreign senders", async () => {
  let calls = 0;
  const background = worker(async () => { calls++; return recordResponse({}); });
  expect((await background.record({ title: "First", artist: "Artist", duration: null })).success).toBe(false);
  expect((await background.record(undefined, { ...sender, url: "https://example.com/" })).success).toBe(false);
  expect(calls).toBe(0);
});

test("provider rate limit persists its Retry-After and blocks subsequent requests", async () => {
  let calls = 0;
  const saved = {};
  const storage = { local: { get: async () => saved, set: async entry => Object.assign(saved, entry) } };
  const first = worker(async () => { calls++; return recordResponse({}, 429, { "Retry-After": "180" }); }, {}, storage);
  const before = Date.now();
  expect((await first.record()).success).toBe(false);
  expect((await first.record()).error).toContain("cooling down");
  expect(saved.lrclibRetryAfter).toBeGreaterThanOrEqual(before + 180000);
  const restarted = worker(async () => { calls++; return recordResponse({}); }, {}, storage);
  expect((await restarted.record()).error).toContain("cooling down");
  expect(calls).toBe(1);
});

test("structured API rejects HTTP 200 HTML and coalesces identical requests", async () => {
  let calls = 0, release;
  const pending = new Promise(resolve => { release = resolve; });
  const background = worker(async () => { calls++; return pending; });
  const a = background.record(), b = background.record();
  await Promise.resolve(); await Promise.resolve();
  release(recordResponse({ trackName: "First", artistName: "Artist", duration: 120, plainLyrics: "words" }));
  expect((await a).record.plainLyrics).toBe("words");
  expect(await b).toEqual(await a);
  expect(calls).toBe(1);
  const html = worker(async () => ({ ok: true, status: 200, headers: { get: () => "text/html" } }));
  expect((await html.record()).success).toBe(false);
});

test("AZLyrics fallback permits only direct lyric pages on the exact HTTPS host", async () => {
  const az = "https://www.azlyrics.com/lyrics/owlcity/fireflies.html";
  const calls = [];
  const background = worker(async target => { calls.push(target); return { ...response(), url: target }; });
  expect((await background.send(az)).success).toBe(true);
  for (const invalid of ["https://azlyrics.com/lyrics/owlcity/fireflies.html", "https://www.azlyrics.com/add.php",
    `${az}?redirect=https://example.com`, "https://user:pass@www.azlyrics.com/lyrics/owlcity/fireflies.html",
    "https://www.azlyrics.com/lyrics/owlcity/../account", "https://www.azlyrics.com.evil.test/lyrics/owlcity/fireflies.html"]) {
    expect((await background.send(invalid)).success).toBe(false);
  }
  expect(calls).toEqual([az]);
});
