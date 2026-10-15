"use strict";
const http = require("node:http");
const fs = require("node:fs");
const path = require("node:path");

function toneWave() {
  const rate = 16000, seconds = 20;
  const bytes = Buffer.alloc(44 + rate * seconds * 2);
  bytes.write("RIFF", 0); bytes.writeUInt32LE(bytes.length - 8, 4); bytes.write("WAVEfmt ", 8);
  bytes.writeUInt32LE(16, 16); bytes.writeUInt16LE(1, 20); bytes.writeUInt16LE(1, 22);
  bytes.writeUInt32LE(rate, 24); bytes.writeUInt32LE(rate * 2, 28); bytes.writeUInt16LE(2, 32);
  bytes.writeUInt16LE(16, 34); bytes.write("data", 36); bytes.writeUInt32LE(bytes.length - 44, 40);
  for (let frame = 0; frame < rate * seconds; frame++) {
    const frequency = frame < rate * 10 ? 440 : 880;
    bytes.writeInt16LE(Math.round(7000 * Math.sin(2 * Math.PI * frequency * frame / rate)), 44 + frame * 2);
  }
  return bytes;
}

const html = `<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Spotifixer Replay Player</title>
<style>body{font:18px system-ui;background:#15211b;color:#eef7f0;max-width:800px;margin:60px auto;padding:20px}button,select{font:inherit;padding:10px;margin:6px}pre{white-space:pre-wrap}audio{display:block;width:100%;margin:25px 0}</style></head>
<body><h1>Spotifixer Replay Player</h1><p>Controlled source for tab-audio capture. No alignment model runs here.</p>
<label>Source <select id="source"><option value="tone.wav">Generated 440 / 880 Hz tones</option><option value="singing.wav">CSD: Head shoulders knees and toes</option></select></label>
<audio id="audio" src="/tone.wav" controls></audio><button id="play">Play</button><button id="pause">Pause</button><button id="seek">Seek to 12 seconds</button>
<p>While this tab plays, invoke the Capture Lab extension with its toolbar icon or Alt+Shift+Y.</p>
<pre id="events"></pre><script>
const audio = document.getElementById('audio'); window.events=[];
document.getElementById('play').onclick=()=>audio.play(); document.getElementById('pause').onclick=()=>audio.pause();
document.getElementById('seek').onclick=()=>{audio.currentTime=12};
document.getElementById('source').onchange=e=>{audio.src='/'+e.target.value;audio.load()};
for(const name of ['play','pause','seeking','seeked','ended','ratechange'])audio.addEventListener(name,()=>{
window.events.push({type:name,wallMs:Date.now(),positionSeconds:audio.currentTime}); document.getElementById('events').textContent=JSON.stringify(window.events,null,2)});
</script></body></html>`;

function serveBytes(req, res, bytes) {
  res.setHeader("Content-Type", "audio/wav"); res.setHeader("Accept-Ranges", "bytes");
  const match = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range || "");
  if (match) {
    const start = Number(match[1]), end = Math.min(Number(match[2] || bytes.length - 1), bytes.length - 1);
    if (start > end || start >= bytes.length) { res.writeHead(416, { "Content-Range": `bytes */${bytes.length}` }); res.end(); return; }
    res.writeHead(206, { "Content-Range": `bytes ${start}-${end}/${bytes.length}`, "Content-Length": end - start + 1 });
    res.end(bytes.subarray(start, end + 1)); return;
  }
  res.setHeader("Content-Length", bytes.length); res.end(bytes);
}

async function startServer(port = 0) {
  const tone = toneWave();
  const singing = path.join(__dirname, "../lyrics-alignment/input/csd/en017a/audio.wav");
  const server = http.createServer((req, res) => {
    const pathname = new URL(req.url, "http://127.0.0.1").pathname;
    if (pathname === "/") { res.setHeader("Content-Type", "text/html; charset=utf-8"); res.end(html); }
    else if (pathname === "/tone.wav") serveBytes(req, res, tone);
    else if (pathname === "/singing.wav" && fs.existsSync(singing)) serveBytes(req, res, fs.readFileSync(singing));
    else { res.writeHead(404); res.end("Not found"); }
  });
  await new Promise((resolve, reject) => { server.once("error", reject); server.listen(port, "127.0.0.1", resolve); });
  return { server, url: `http://127.0.0.1:${server.address().port}` };
}
module.exports = { startServer, toneWave };
if (require.main === module) startServer(Number(process.env.PORT || 43127)).then(({ url }) => console.log(`Replay player: ${url}`));
