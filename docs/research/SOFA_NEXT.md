# SOFA recovery and next implementation

Historical08:15UTC recovery note. Owner resumed08:20UTC; source and streaming
contracts now pass, validation is running. **Current PROJECT_STATUS.md supersedes
the job/status/next-action statements below.** Original failed receipts remain.

October16 ~08:15UTC allowance checkpoint. Existing deadline October18 02:00UTC.
One verified same-chat heartbeat at October16 10:36UTC/06:36Toronto. No owned jobs.

Read current PROJECT_STATUS first. Keep one agent/model job. No new cloud, paid
API, upload/push/rollout. All human timing annotations remain evaluation only.

Assets in `experiments/online-nus/results/sofa-assets-v1/combined.ckpt` COMPLETE:
1,218,211,678bytes SHA f75a1722b06087d6152f538b8b2cab5205cb089d053cdcbc46d3e73d393fb6f8.
HF Silasimo/SOFA-combined@03b84b6fddbd265d4f413db5441460df1cf775b5.
Code qiuqiao/SOFA@9549c6a86d16019c817eefe4bb8183405da524cc,72files in
`results/sofa-inventory-v1/source`; inventory downloaded657708bytes. CodeMIT,
weightsCC-BY-NC-SA research only, SynthGT/EnglishGTSinger, overlap unknown.
SingAlign's promising English head was not obtained: linked repo and official
unauthenticated API returned404. That is an access gap, not model quality evidence.

`verify_sofa.py` untracked at checkpoint must be committed. Exec35488 exited1:
safe torch.load(weights_only=True,mmap=True) worked, unsafe globals EMPTY;
original LitForcedAlignmentTask and minimal exact-module wrapper loaded STRICTLY;
CPU outputs matched EXACTLY. CPU/GPU max-logit error exceeded1e-3, actual value
was lost by assertion-before-receipt. Failed source/failure preserved in
`results/sofa-contract-v1/`. Add --output to use a newv2, persist measurements
before assertions, test TF32disabled explicitly; do not loosen tolerance casually.
No running GPU/helper/download process. Existing dependencies sufficient.

Model101,504,298parameters, head42x128. model_config hidden128, factor3,7levels,
channels_scale1.5; UNet pads time to multiple2187. Original `.forward` branches:
frame logits=raw[:,:,2:], boundary=raw[:,:,0], CTC=cat(raw[:,:,[1]],raw[:,:,3:]).
Both frame/SP and CTC/blank have40classes in exact existing CMU39phone order.
Only CTC channel1 is blank; frame channel2 is SP. Keep branch semantics explicit.

Canonical preprocessing inspected in upstream predict_step:44100Hz,128HTKmel,
nfft2048/win1024/hop512,fmin40/fmax16000,zero center padding; log clamp1e-5;
normalize each supplied mel window by its own global mean/std; repeat each mel
frame4times before forward. Native output period128/44100seconds. Original crops
to int(duration*44100*4/512). GroupNorm and symmetric convolutions use full window:
full-song outputs cannot establish streaming availability or be reused as causal.

Possible adapter to implement AFTER contract success: packet-only16kPCM API,
bounded~6seconds of past audio, .24second cadence initially subject to measured
compute. Upsample received audio only. Align rolling native window start to
global512sample mel grid (not arbitrary packet edge); preserve global CTC frame
times and emit each new frame once, crop at actual received endpoint, never
revise earlier emissions using future audio. Resample a slightly larger16khistory
whose origin is a multiple160samples, then slice at the native512sample grid;
that preserves exact441/160phase. Keep previous global emitted-frame count and
refuse gaps/future frames. First input may require NN zero padding to2187frames;
measure actual readiness/compute/startup rather than inferring it from weights.

First test real saved16k tabcapture fixture and replace future after a prefix;
earlier emitted outputs must remain unchanged. Record cold/warm GPU memory and
latency. No WAV/reference path accepted by worker. Source/model hashes and
original/minimal/parity receipts needed. Existing extension captures16k; a native
44.1kbenchmark would be a separate hypothetical capture path. Then freeze a
bounded first-listen trial, all5predictions before human scoring, no tuning to
those references. Do actual implementation and follow the evidence afterward.

Resource downloads now~3.36GiB/5GiB. Current files were~12GiB before1.135GiBasset;
check fresh inventory/free disk before writing another large inference state.
No compact-state export yet; original mmap checkpoint can avoid another406MBcopy.
Model contract/stats are not accuracy. Do not promote these research weights yet.
