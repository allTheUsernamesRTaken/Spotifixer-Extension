const fs=require('node:fs');
const path=require('node:path');
const {spawn}=require('node:child_process');
const {test,expect,chromium}=require('@playwright/test');
const root=path.resolve(__dirname,'..');

test('real tab capture reaches the experimental CPU model and clears on pause, seek, track change and stop',async()=>{
  test.skip(process.env.SPOTIFIXER_STREAM_E2E!=='1','Opt-in local checkpoint and controlled captured-audio fixture; no quality claim.');
  test.setTimeout(90000);
  const state=process.env.SPOTIFIXER_STREAM_STATE || path.join(root,'experiments/streaming-pilot/results',`live-capture-${Date.now()}`);
  if(fs.existsSync(state))throw new Error('Preserve old capture evidence; choose a new state directory');
  fs.mkdirSync(state,{recursive:true});
  const sources=['sync-background.js','sync-client.js','sync-offscreen.js','sync-pcm-worklet.js','popup.html','popup.js',
    'local_sync/server.py','experiments/streaming-pilot/serve_stream.py','experiments/streaming-pilot/stream_session.py',
    'experiments/streaming-pilot/mel_model.py','experiments/streaming-pilot/incremental_model.py','tests/sync-live-roundtrip.spec.js'];
  for(const source of sources){const target=path.join(state,'source',source);fs.mkdirSync(path.dirname(target),{recursive:true});fs.copyFileSync(path.join(root,source),target);}
  const checkpoint=process.env.SPOTIFIXER_STREAM_CHECKPOINT || path.join(root,'experiments/streaming-pilot/results/mel-learning-controls-v2/checkpoint.pt');
  const deadline=Number(process.env.SPOTIFIXER_WORK_DEADLINE);
  if(!Number.isFinite(deadline)||deadline<Date.now()/1000+60)throw new Error('A live work-period deadline is required');
  const log=fs.openSync(path.join(state,'helper.log'),'wx');
  const helper=spawn(path.join(root,'experiments/lyrics-alignment/.venv/Scripts/python.exe'),
    ['-X','utf8','experiments/streaming-pilot/serve_stream.py','--checkpoint',checkpoint,'--state',state,'--deadline',String(deadline)],
    {cwd:root,windowsHide:true,stdio:['ignore',log,log]});
  const context=await chromium.launchPersistentContext('',{channel:'chromium',headless:true,ignoreDefaultArgs:['--mute-audio'],
    args:[`--disable-extensions-except=${root}`,`--load-extension=${root}`,'--enable-unsafe-extension-debugging']});
  let player,popup;const observations=[];
  const events=()=>{
    const directory=path.join(state,'jobs');if(!fs.existsSync(directory))return [];
    return fs.readdirSync(directory).flatMap(id=>{
      const file=path.join(directory,id,'events.jsonl');
      return fs.existsSync(file)?fs.readFileSync(file,'utf8').trim().split('\n').filter(Boolean).flatMap(line=>{
        try{return [{session_id:id,...JSON.parse(line)}];}catch{return [];}
      }):[];
    });
  };
  try{
    await expect.poll(()=>fs.readFileSync(path.join(state,'helper.log'),'utf8').includes('Experimental streaming helper'),{timeout:15000}).toBe(true);
    const key=fs.readFileSync(path.join(state,'helper-key.txt'),'utf8').trim();
    const sample=path.join(root,'experiments/lyrics-alignment/input/csd/en017a');
    const lyrics=fs.readFileSync(path.join(sample,'lyrics.txt'),'utf8').trim();
    const audio=fs.readFileSync(path.join(sample,'audio.wav'));
    const worker=context.serviceWorkers()[0] || await context.waitForEvent('serviceworker');
    const extensionId=new URL(worker.url()).hostname;
    await worker.evaluate(async({key,lyrics})=>{
      await chrome.storage.local.set({syncHelperKey:key,syncExperimentalStreaming:true});
      const realFetch=globalThis.fetch.bind(globalThis);
      globalThis.fetch=async(url,options)=>{
        const parsed=new URL(url);if(parsed.origin==='http://127.0.0.1:43128')return realFetch(url,options);
        const html=parsed.pathname==='/serp.php'?"<a href='/artist/CSD/1'>CSD</a>":parsed.pathname==='/artist/CSD/1'
          ?"<a href='/lyric/101/CSD/Head+shoulders'>Head shoulders</a><a href='/lyric/102/CSD/Next+fixture'>Next fixture</a>"
          :`<pre id='lyric-body-text'>${lyrics}</pre>`;
        return new Response(html,{status:200});
      };
    },{key,lyrics});
    await context.route('https://open.spotify.com/fixture.wav',route=>{
      const range=/^bytes=(\d+)-(\d*)$/.exec(route.request().headers().range||'');
      if(!range)return route.fulfill({contentType:'audio/wav',headers:{'Accept-Ranges':'bytes'},body:audio});
      const start=Number(range[1]),end=Math.min(Number(range[2]||audio.length-1),audio.length-1);
      return route.fulfill({status:206,contentType:'audio/wav',headers:{'Accept-Ranges':'bytes',
        'Content-Range':`bytes ${start}-${end}/${audio.length}`},body:audio.subarray(start,end+1)});
    });
    await context.route('https://open.spotify.com/',route=>route.fulfill({contentType:'text/html',body:`<!doctype html>
      <title>Head shoulders • CSD</title><style>body{background:#121212;color:white;font:18px Arial;margin:30px}</style>
      <div data-testid="context-item-info-title"><a href="/track/live-fixture">Head shoulders</a></div>
      <div data-testid="context-item-info-subtitles"><a>CSD</a></div>
      <button data-testid="lyrics-button" data-active="true">Lyrics</button>
      <div style="--lyrics-color-background:black"><span>Lyrics unavailable</span></div>
      <span data-testid="playback-position">0:00</span>
      <div data-testid="playback-progressbar"><input type="range" min="0" max="1" step="5000" value="0"></div>
      <button id="toggle" data-testid="control-button-playpause" aria-label="Play">Play</button>
      <audio src="/fixture.wav" preload="auto"></audio><script>
      const audio=document.querySelector('audio'),button=document.querySelector('#toggle'),slider=document.querySelector('input');
      button.onclick=()=>audio.paused?audio.play():audio.pause();
      setInterval(()=>{slider.setAttribute('max',String(audio.duration*1000));slider.setAttribute('value',String(audio.currentTime*1000));
        document.querySelector('[data-testid="playback-position"]').textContent='0:'+Math.floor(audio.currentTime).toString().padStart(2,'0');
        button.setAttribute('aria-label',audio.paused?'Play':'Pause');},50);
      window.displayEvents=[];setInterval(()=>{const node=document.querySelector('[data-spotifixer] [aria-current="true"]');
        displayEvents.push({position:audio.currentTime,wall_ms:Date.now(),line_index:node?Number(node.dataset.lyricIndex):null});},50);
      </script>`}));
    player=await context.newPage();await player.goto('https://open.spotify.com/');
    await expect(player.locator('[data-spotifixer] [data-lyric-index]')).toHaveCount(4);
    const cdp=await context.browser().newBrowserCDPSession();
    const {targetInfos}=await cdp.send('Target.getTargets',{filter:[{type:'tab',exclude:false}]});
    const target=targetInfos.find(target=>target.url===player.url());
    await cdp.send('Extensions.triggerAction',{id:extensionId,targetId:target.targetId});
    popup=await context.newPage();await popup.goto(`chrome-extension://${extensionId}/popup.html`);
    await expect(popup.locator('#experimental-streaming')).toBeChecked();
    await player.bringToFront();const popupCDP=await context.newCDPSession(popup);
    await popupCDP.send('Runtime.evaluate',{expression:"document.querySelector('#start-sync').click()",userGesture:true});
    await expect(popup.locator('#sync-status')).toContainText('Live lyric sync',{timeout:15000});
    await popup.screenshot({path:path.join(state,'live-popup.png'),clip:{x:0,y:0,width:360,height:700}});
    await player.locator('#toggle').click();
    await expect.poll(()=>events().length,{timeout:10000}).toBeGreaterThan(4);
    observations.push({action:'playing',events:events().length});
    const beforePause=events().at(-1).session_id;
    await player.locator('#toggle').click();
    await expect(player.locator('[aria-current="true"]')).toHaveCount(0);
    await expect.poll(()=>popup.evaluate(()=>chrome.runtime.sendMessage({type:'syncGetState'}).then(x=>x.state?.id)),{timeout:5000}).not.toBe(beforePause);
    await player.locator('audio').evaluate(audio=>{audio.currentTime=5;});
    await player.locator('#toggle').click();
    await expect.poll(()=>events().some(event=>event.position>5.2),{timeout:10000}).toBe(true);
    observations.push({action:'seek-resume',events:events().length});
    const beforeChange=events().at(-1).session_id;
    await player.locator('[data-testid="context-item-info-title"] a').evaluate(link=>{link.textContent='Next fixture';link.setAttribute('href','/track/live-next');});
    await expect.poll(()=>events().some(event=>event.session_id!==beforeChange&&event.response.track_key.includes('/track/live-next')),{timeout:10000}).toBe(true);
    await popupCDP.send('Runtime.evaluate',{expression:"document.querySelector('#stop-sync').click()",userGesture:true});
    await expect.poll(()=>worker.evaluate(async()=>(await chrome.tabCapture.getCapturedTabs()).some(tab=>tab.status==='active'||tab.status==='pending'))).toBe(false);
    await expect(player.locator('[aria-current="true"]')).toHaveCount(0);
    const received=events();expect(received.every(event=>event.packet_bytes<=7680&&event.response.timings===null)).toBe(true);
    expect(received.some(event=>Number.isFinite(event.response.prediction?.latest_acoustic_time))).toBe(true);
    expect(fs.existsSync(path.join(state,'cache'))).toBe(false);
    const display=await player.evaluate(()=>displayEvents);
    await player.screenshot({path:path.join(state,'stopped.png')});
    fs.writeFileSync(path.join(state,'browser-receipt.json'),JSON.stringify({passed:true,
      mode:'controlled Chromium real tabCapture → PCM → CPU model/tracker → extension; not Spotify catalog playback or quality gold',
      checkpoint,at:new Date().toISOString(),observations,packets:received.length,
      nonabstaining_packets:received.filter(event=>event.response.line_index!==null).length,
      display_events:display,simulated_metadata_change_same_audio:true,
      timestamp_cache_created:false,active_capture_after_stop:false},null,2));
  }finally{
    if(player)await player.screenshot({path:path.join(state,'final-state.png')}).catch(()=>{});
    await context.close();helper.kill();fs.closeSync(log);
  }
});
