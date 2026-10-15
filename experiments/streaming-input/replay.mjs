import fs from "node:fs";
import { pathToFileURL } from "node:url";
import { StreamLedger } from "./stream-ledger.mjs";

export function replay(report, wav, profile = "ordered") {
  if (wav.toString("ascii", 0, 4) !== "RIFF" || wav.readUInt32LE(24) !== 16000 || wav.readUInt16LE(22) !== 1) throw new Error("Expected exported mono 16kHz WAV");
  const deliveries = report.chunks.map(chunk => ({ chunk,
    at: chunk.observedAfterMs + (profile === "reordered" && chunk.sequence % 4 === 1 ? 2200 : 0) }));
  if (profile === "duplicate" && deliveries.length) deliveries.push({ ...deliveries[0], at: deliveries[0].at + 1 });
  deliveries.sort((a, b) => a.at - b.at);
  const committed = [];
  const ledger = new StreamLedger({ onCommit: packet => committed.push(Buffer.from(packet.pcm)) });
  let prefixChecks = 0;
  for (const { chunk, at } of deliveries) {
    if (chunk.endSample / 16 > at + 250) throw new Error("Packet contains samples ahead of observed capture time");
    const bytes = wav.subarray(44 + chunk.startSample * 2, 44 + chunk.endSample * 2);
    ledger.accept({ ...chunk, pcm: bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) });
    if (ledger.committedSamples > Math.max(...deliveries.filter(item => item.at <= at).map(item => item.chunk.endSample))) throw new Error("Committed undelivered audio");
    prefixChecks++;
  }
  if (ledger.pending.size || !Buffer.concat(committed).equals(wav.subarray(44))) throw new Error("Replay did not reconstruct the exact captured PCM");
  return { profile, committedSamples: ledger.committedSamples, durationSeconds: ledger.committedSamples / 16000,
    duplicates: ledger.duplicates, maxBuffered: ledger.maxBuffered, prefixChecks, exactPCM: true };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [reportPath, wavPath] = process.argv.slice(2);
  if (!reportPath || !wavPath) throw new Error("Usage: node replay.mjs capture.json capture.wav");
  const report = JSON.parse(fs.readFileSync(reportPath)); const wav = fs.readFileSync(wavPath);
  console.log(JSON.stringify(["ordered", "reordered", "duplicate"].map(profile => replay(report, wav, profile)), null, 2));
}
