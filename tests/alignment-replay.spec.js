const fs = require("node:fs");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const { test, expect } = require("@playwright/test");
const { toneWave } = require("../experiments/streaming-input/harness.cjs");
const lab = path.join(__dirname, "../experiments/streaming-alignment");

function fixture() {
  const lines = ["first <script> lyric", "second line"];
  const events = [
    { sequence: 0, prefix_end: 2, available_at: 3, line_index: 0, reason: "lexical_match", lexical_support: .8, inference_seconds: 1, queue_seconds: 0, revisions: [] },
    { sequence: 1, prefix_end: 4, available_at: 5, line_index: 1, reason: "lexical_match", lexical_support: .9, inference_seconds: 1, queue_seconds: 0, revisions: [{ line_index: 0 }] },
  ];
  const evaluation = { duration_seconds: 20, correct_line_coverage: .3, sung_abstention_rate: .4,
    accuracy_when_predicting: .5, stable_acquisition_delay_seconds: { p95: 2 }, unacquired_lines: 1, line_count: 2,
    per_line: lines.map((text, line_index) => ({ text, line_index, start: line_index * 4 + 1, end: line_index * 4 + 4, coverage: line_index * .5 })) };
  return { songs: [{ title: "Mechanics fixture", lines, events, evaluation, audio_url: "data:audio/wav;base64," + toneWave().toString("base64"),
    run: { status: "complete", gpu: "Fixture" }, provenance: "Synthetic mechanics fixture; no model quality evidence" }] };
}

test("replay uses availability and keeps lyrics as text", async ({ page }) => {
  const data = JSON.stringify(fixture()).replaceAll("<", "\\u003c");
  await page.setContent(fs.readFileSync(path.join(lab, "replay.html"), "utf8").replace("__DATA__", data));
  await page.waitForFunction(() => document.getElementById("audio").readyState > 0);
  await page.evaluate(() => seekReplay(2.9));
  await expect(page.locator("#prediction")).toHaveText("Abstaining");
  await page.evaluate(() => seekReplay(3.1));
  await expect(page.locator("#prediction")).toHaveText("1. first <script> lyric");
  await expect(page.locator("#prediction script")).toHaveCount(0);
  await page.evaluate(() => seekReplay(4.9));
  expect(await page.evaluate(() => replayState.eventSequence)).toBe(0);
  await page.evaluate(() => seekReplay(5.1));
  expect(await page.evaluate(() => replayState.eventSequence)).toBe(1);
  await expect(page.locator("#delay")).toContainText("1 boundary correction");
});

test("failure navigation and keyboard seeking are inspectable", async ({ page }) => {
  await page.setContent(fs.readFileSync(path.join(lab, "replay.html"), "utf8").replace("__DATA__", JSON.stringify(fixture()).replaceAll("<", "\\u003c")));
  await page.waitForFunction(() => document.getElementById("audio").readyState > 0);
  await page.getByRole("button", { name: "Line 1 · 0.0%" }).click();
  await expect(page.locator("#clock")).toHaveText("1.00 s");
  await page.locator("#playhead").focus();
  await page.keyboard.press("ArrowRight");
  await expect(page.locator("#clock")).toHaveText("1.01 s");
  await expect(page.locator("#provenance")).toContainText("Synthetic mechanics fixture");
});

test("late inference drain and fatal termination remain inspectable", async ({ page }) => {
  const data = fixture();
  data.songs[0].events.push({ ...data.songs[0].events[1], sequence: 2, prefix_end: 20, available_at: 24 });
  await page.setContent(fs.readFileSync(path.join(lab, "replay.html"), "utf8").replace("__DATA__", JSON.stringify(data).replaceAll("<", "\\u003c")));
  await page.waitForFunction(() => document.getElementById("audio").readyState > 0);
  await page.evaluate(() => seekReplay(24));
  expect(await page.evaluate(() => replayState.eventSequence)).toBe(2);
  await expect(page.locator("#clock")).toHaveText("24.00 s");
  await expect(page.locator("#reference")).toHaveText("No annotated singing");
  data.songs[0].run.status = "failed";
  await page.goto("about:blank");
  await page.setContent(fs.readFileSync(path.join(lab, "replay.html"), "utf8").replace("__DATA__", JSON.stringify(data).replaceAll("<", "\\u003c")));
  await page.waitForFunction(() => document.getElementById("audio").readyState > 0);
  await page.evaluate(() => seekReplay(24));
  await expect(page.locator("#prediction")).toHaveText("Abstaining");
  await expect(page.locator("#uncertainty")).toContainText("Run terminated");
});

test("actual CSD replay loads local audio and exposes measured events", async ({ page }) => {
  const replay = path.join(lab, "results/smoke/replay.html");
  test.skip(!fs.existsSync(replay), "Run the documented CSD smoke command to create local evidence");
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.goto(pathToFileURL(replay).href);
  await page.waitForFunction(() => document.getElementById("audio").readyState > 0);
  const first = await page.evaluate(() => JSON.parse(document.getElementById("data").textContent).songs[0].events.find(e => e.line_index !== null));
  expect(first).toBeDefined();
  await page.evaluate(time => seekReplay(time), first.available_at + .01);
  expect(await page.evaluate(() => replayState.eventSequence)).toBe(first.sequence);
  await expect(page.locator("#prediction")).not.toHaveText("Abstaining");
  await page.screenshot({ path: path.join(lab, "results/smoke/replay-screenshot.png"), fullPage: true });
  expect(errors).toEqual([]);
});

for (const [batch, count] of [["development-final", 6], ["evaluation", 8]]) {
  test(`actual ${batch} replay loads every recording and its failure cases`, async ({ page }) => {
    const replay = path.join(lab, "results", batch, "replay.html");
    test.skip(!fs.existsSync(replay), "Complete the documented fixed batch to create local evidence");
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.goto(pathToFileURL(replay).href);
    await expect(page.locator("#song option")).toHaveCount(count);
    const audit = [];
    for (let index = 0; index < count; index++) {
      await page.selectOption("#song", String(index));
      await page.waitForFunction(() => { const audio = document.getElementById("audio"); return audio.readyState > 0 && audio.currentSrc === audio.src; });
      await page.locator("#failures button").first().click();
      await page.evaluate(() => seekReplay(replayState.time + .05));
      const state = await page.evaluate(() => ({ ...replayState, audioDuration: document.getElementById("audio").duration }));
      expect(state.referenceLines.length).toBeGreaterThan(0);
      expect(Number.isFinite(state.audioDuration)).toBe(true);
      audit.push({ option: index, ...state });
    }
    await page.selectOption("#song", "0");
    await page.waitForFunction(() => { const audio = document.getElementById("audio"); return audio.readyState > 0 && audio.currentSrc === audio.src; });
    await page.evaluate(() => {
      const song = JSON.parse(document.getElementById("data").textContent).songs[0];
      const wrong = song.events.find(e => e.line_index !== null && song.evaluation.per_line.some(r => r.start <= e.available_at && e.available_at < r.end && r.line_index !== e.line_index));
      if (wrong) seekReplay(wrong.available_at + .01);
      else document.querySelector("#failures button").click();
    });
    await page.screenshot({ path: path.join(lab, "results", batch, "replay-screenshot.png"), fullPage: true });
    fs.writeFileSync(path.join(lab, "results", batch, "browser-audit.json"), JSON.stringify({ errors, recordings: audit }, null, 2));
    expect(errors).toEqual([]);
  });
}
