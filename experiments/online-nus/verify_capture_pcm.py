"""Bit-parity check against the actual checked-in JavaScript audio worklet."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from capture_pcm import render_pcm16
from prepare_muljam import HERE,ROOT,sha256,atomic_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'results/sofa-pcm-contract-v2.json')
    args=parser.parse_args()
    if args.output.exists(): raise FileExistsError('Preserve contract receipt')
    edge=np.asarray([-1.2,-1.,-.9999,-1.5/32768,-.5/32768,0.,.5/32767,1.5/32767,.9999,1.,1.2],dtype=np.float32)
    values=np.r_[edge,np.random.default_rng(7).uniform(-1.2,1.2,16000-len(edge)).astype(np.float32)]
    code='''const fs=require("fs"),vm=require("vm");let Processor,out;
vm.runInNewContext(fs.readFileSync("sync-pcm-worklet.js","utf8"),{
AudioWorkletProcessor:class{constructor(){this.port={postMessage:m=>out=Array.from(new Int16Array(m.pcm))}}},
registerProcessor:(name,cls)=>Processor=cls});
const input=Float32Array.from(JSON.parse(fs.readFileSync(0,"utf8")));
new Processor().process([[input]]);process.stdout.write(JSON.stringify(out));'''
    response=subprocess.run(['node','-e',code],input=json.dumps(values.tolist()),capture_output=True,text=True,check=True,cwd=ROOT)
    expected=np.asarray(json.loads(response.stdout),dtype=np.int16)
    actual=(render_pcm16(values)*32768).astype(np.int16)
    if not np.array_equal(expected,actual): raise ValueError('Worklet quantization mismatch')
    receipt={'passed':True,'samples':len(values),'clipped_samples':int(np.count_nonzero(np.abs(values)>1)),
        'actual_worklet_bit_parity':True,'actual_worklet_sha256':sha256(ROOT/'sync-pcm-worklet.js'),
        'renderer_source_sha256':sha256(HERE/'capture_pcm.py'),'verification_source_sha256':sha256(__file__),
        'role':'Isolated actual workletNodeVM contract; not liveSpotify capture or exact browserresampler equivalence'}
    atomic_json(args.output,receipt); print(json.dumps(receipt),flush=True)


if __name__=='__main__': main()
