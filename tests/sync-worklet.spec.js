const fs=require('node:fs');
const path=require('node:path');
const vm=require('node:vm');
const {test,expect}=require('@playwright/test');

test('live and cache packet sizes preserve stereo downmix, PCM conversion, epoch reset and partial flush',()=>{
  let Processor;const messages=[];
  const scope=vm.createContext({AudioWorkletProcessor:class{constructor(){this.port={postMessage:value=>messages.push(value)};}},
    registerProcessor:(name,klass)=>{Processor=klass;}});
  vm.runInContext(fs.readFileSync(path.join(__dirname,'../sync-pcm-worklet.js'),'utf8'),scope);
  for(const size of [3840,16000]){
    const processor=new Processor({processorOptions:{packetSamples:size}});messages.length=0;
    processor.port.onmessage({data:{type:'reset',epoch:7}});
    for(let left=0;left<size;left+=128)processor.process([[new Float32Array(128).fill(.5),new Float32Array(128).fill(-.25)]]);
    expect(messages).toHaveLength(1);expect(messages[0].epoch).toBe(7);
    const pcm=new Int16Array(messages[0].pcm);expect(pcm).toHaveLength(size);
    expect(new Set(pcm)).toEqual(new Set([4096]));
    processor.process([[new Float32Array(128).fill(-1)]]);
    processor.port.onmessage({data:{type:'flush',requestId:'tail'}});
    expect(new Int16Array(messages[1].pcm)).toHaveLength(128);expect(new Int16Array(messages[1].pcm)[0]).toBe(-32768);
    processor.process([[new Float32Array(128).fill(.5)]]);
    processor.port.onmessage({data:{type:'reset',epoch:8}});
    processor.port.onmessage({data:{type:'flush',requestId:'cleared'}});
    expect(messages[2].pcm.byteLength).toBe(0);expect(messages[2].epoch).toBe(8);
  }
  expect(()=>new Processor({processorOptions:{packetSamples:123}})).toThrow();
});
