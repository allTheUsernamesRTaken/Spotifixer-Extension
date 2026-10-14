const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { test, expect } = require("@playwright/test");

const source = fs.readFileSync(path.join(__dirname, "..", "background.js"), "utf8");
const url = "https://www.lyrics.com/serp.php?st=Test&qtype=2";
const sender = { id: "test-extension", url: "https://open.spotify.com/" };

function worker(fetch, overrides = {}) {
  let listener;
  const context = vm.createContext({
    URL, AbortController, setTimeout, clearTimeout, fetch,
    chrome: { runtime: { id: sender.id, onMessage: { addListener: fn => { listener = fn; } } } },
    ...overrides,
  });
  vm.runInContext(source, context);
  return {
    send: (target = url, from = sender) => new Promise(resolve => listener({ type: "fetchLyricsPage", url: target }, from, resolve)),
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
