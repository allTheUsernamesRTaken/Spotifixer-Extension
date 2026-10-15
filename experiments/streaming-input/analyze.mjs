import fs from "node:fs";
import { pathToFileURL } from "node:url";
import { replay } from "./replay.mjs";

export function analyze(report, wav) {
  const replayResults = ["ordered", "reordered", "duplicate"].map(profile => replay(report, wav, profile));
  const samples = (wav.length - 44) / 2;
  let squares = 0, peak = 0, nonzero = 0;
  for (let offset = 44; offset < wav.length; offset += 2) {
    const sample = wav.readInt16LE(offset) / 32768;
    squares += sample * sample;
    peak = Math.max(peak, Math.abs(sample));
    if (sample !== 0) nonzero++;
  }
  const sources = {};
  const backwards = [];
  let previous;
  for (const snapshot of report.snapshots) {
    const source = snapshot.positionSource || "unavailable";
    sources[source] = (sources[source] || 0) + 1;
    if (previous?.track === snapshot.track && Number.isFinite(previous.positionSeconds)
      && Number.isFinite(snapshot.positionSeconds) && snapshot.positionSeconds < previous.positionSeconds - 0.5) {
      backwards.push({ afterMs: snapshot.wallMs - report.startedWallMs,
        fromSeconds: previous.positionSeconds, toSeconds: snapshot.positionSeconds });
    }
    previous = snapshot;
  }
  const callbackOffsets = report.chunks.map(chunk => chunk.observedAfterMs - chunk.endSample / 16).sort((a, b) => a - b);
  const percentile = fraction => callbackOffsets[Math.floor((callbackOffsets.length - 1) * fraction)] ?? null;
  return {
    status: report.status, track: report.tab?.title, source: report.tab?.url,
    audio: { samples, durationSeconds: samples / 16000, sampleRate: 16000, channels: 1,
      chunks: report.chunks.length, bytes: wav.length, rms: Math.sqrt(squares / samples),
      peak, nonzeroFraction: nonzero / samples,
      clippedInputSamples: report.chunks.reduce((count, chunk) => count + chunk.clippedSamples, 0) },
    callbackOffsetFromSampleClockMs: { min: percentile(0), p50: percentile(0.5), p95: percentile(0.95), max: percentile(1),
      meaning: "Includes capture startup and buffering; not network or alignment latency." },
    clock: { snapshots: report.snapshots.length, sources, backwards, first: report.snapshots[0], last: report.snapshots.at(-1),
      note: "Backward positions can be seeks, track-clock resets, or an unsuitable media element. Review their source." },
    replay: replayResults,
  };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [reportPath, wavPath, outputPath] = process.argv.slice(2);
  if (!reportPath || !wavPath) throw new Error("Usage: node analyze.mjs capture.json capture.wav [analysis.json]");
  const output = JSON.stringify(analyze(JSON.parse(fs.readFileSync(reportPath)), fs.readFileSync(wavPath)), null, 2);
  if (outputPath) fs.writeFileSync(outputPath, output + "\n");
  console.log(output);
}
