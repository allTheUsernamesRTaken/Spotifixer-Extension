const { defineConfig } = require("@playwright/test");

module.exports = defineConfig({
  testDir: "./tests",
  fullyParallel: true,
  // Real tab audio and offscreen AudioContexts share host browser/audio resources.
  // Keep the full suite deterministic on the same machine used for GPU experiments.
  workers: 1,
  use: { browserName: "chromium", headless: true },
});
