# Historical checkpoint preserved 2026-10-17T06:23Z

Historical state/commands only. PROJECT_STATUS.md contains current jobs and
authority; do not run this checkpoint's next actions as current instructions.

Updated 2026-10-17T06:05Z. **Feature incomplete. Studio curriculum complete;
fresh human-phone acoustic training running.** Native Goal exists in this chat;
previous chat remains paused. Starting checkpoint: 2d7b623. Authority: [AGENTS.md](../AGENTS.md).

- Deadline: **October 17, 2026, 22:00 Toronto = October 18 02:00Z,
  epoch1792288800**. Preserve resumable work then; unfinished is not success.
- One agent / one heavy GPU job. No paid run, upload, push or public rollout.
  First paid cloud run needs an approved maximum charge and total spending
  ceiling. Laptop sufficient; prior storage caps removed, about16.3GiB free at01:54Z.
- Scratch is primary. Full pretrained encoder is a comparison; neither must win.
  All learned primary weights began fresh; fixed spectral processing is explicit.
- Preserved history: [closed SOFA period](PROJECT_STATUS_20261016_SOFA_CLOSED.md),
  [00:20 checkpoint](PROJECT_STATUS_20261017_0020.md),
  [02:02 archive](PROJECT_STATUS_20261017_0202.md).
  Historical next actions are not current authority.
- Goal tool reported PAUSED after the interruption at05:47Z. Latest owner
  continuation authorizes current work; available status API cannot resume it.
  No replacement Goal created, no completion claimed, previous chat remains paused.

## Data

Human-author MUSDB18 sections are primary while the owner requests DALI access:
**74 training songs / 50 artists; 16 dev songs / 10 artists**, 4.643h training
music / **2.480h transcribed vocal sections**, 1,254 text +635 gap crops.
Coarse3–12s sections are not exact sung-line starts/ends. Ambiguous competing
text rejected. Original studio-vocal energy is an optional weak activity target.
No acoustic teacher generated these words; real inference receives mixtures.

Owner reported all12 checks across six recordings good, zero issues. Fixed
artist-name hashing and representative words/gap selection; not first12 or
uniform segment sampling. [Scoped report](evidence/2026-10-16/musdb-owner-spotcheck-v1.json)
binds actual source hashes; no inferred per-field verdicts, exact boundaries or
whole-corpus certification. Do not ask for this review/export again.

Artist split fixed before labels. Official test audio remains zipped/unopened;
no test lyric/word references downloaded. Normalized aliases excluded; unknown
aliases remain a risk. Corpus: experiments/streaming-pilot/results/musdb-corpus-v1;
manifest SHA256 3eac357f6681b57adc53a3dddad1356654033454f6ba057e5d16a4382f7a9b7e.
Original public archive MD5 verified; sources/weights/results ignored.

MulJam200 weak pilot preserved/quarantined after wrong-word/language findings.
Three inspected metal charts stay regression; four exact English UltraStar pairs
are a tiny supplement, two mismatches rejected, Jonathan Coulton reserved.
DALI v2 access pending owner request; no files acquired. [Source provenance](research/HUMAN_TIMED_SOURCES.md).
Existing five inspected songs are regression, not untouched test data.

New small phonetic supplement: NUS-48E original human sung-phone labels, not
spoken automatic annotations.48performances/20compositions/12singers; fixed9train/
3dev singers before payloads. About1.093GB originals+219MB16kPCM, source formats
include24bit stereo and16bit mono. Original timestamps retained; overlapping,
unknown and zero-phone frames masked. All48 activity/time checks complete;
**ADIZ-09 quarantined** for2.88s offset candidate globally/in all thirds. Four
paired plots visually inspected; no listening or phone-by-phone certification.
36train/11accepteddev recordings, overlapping compositions; not final test data.
Research-only official README/citation terms preserved. [Source/preflight receipt](evidence/2026-10-17/nus-human-phone-source-and-fit-v1.json).

## Models and actual results

Raw CNN/GRU scratch attempts and matched500-update CNN-kernel initialization
control remain frozen failures, not convergence-limit findings. Original
recomputed-window model/receipts unchanged. See archived checkpoints.

Primary scratch: **2,068,766-parameter spectral CNN/three uni-GRU**, fixed80mel
bands +energy, per-frame normalization, cached state,20ms frames/25ms window.
Original main fit stopped at7180 with optimizer/RNG/source saved. Terminal
fixed16text/16gap controls: train CER89.49%, dev85.33%; weak real/reversed lexical
difference. Parent160-section dev CER88.15% at the continuation's initial evaluation.

Secondary: **63,636,510-parameter official speech Emformer encoder**, fresh
character CTC/activity heads,40ms frames,160ms blocks +40ms right context plus
12.5ms real spectral lookahead. Full pilot completed2000 updates in1550.24s,
peak1.76GBGPU. Same160 dev identities; one fewer train crop and73 eligible songs.
Architecture/capacity/context/prefix gradients/LRs differ from small scratch;
**not a pure initialization ablation**.

| Frozen model / selector | Dev CER | jam01 correct coverage | All-display precision |
| --- | ---: | ---: | ---: |
| Scratch7180, repaired tracker |88.15%|0%|0%|
| Scratch10180, continued LR / latest |82.77%|0%|0%|
| Emformer800, original mean-loss selector |84.47%|0.405%|19.06%|
| Emformer1900, separately reported best CER |69.56%|0.516%|4.48%|

All listed checkpoints fail to stably acquire any of42 lines. Predictions freeze before
exposed references enter scoring. Lower CER does not establish highlighting.
Best-CER replay CPU serviceP95 .204s, warm P95 queue0, cold maximum queue2.112s;
concurrent training/CPU work, excludes capture/transport, not isolated runtime.
Full pretrained fixed16-text controls: train/dev CER62.13/69.83%;
real versus reversed textCTC2.10/3.48 and2.85/3.80. It learns some acoustic order
but still fails the product task. [Terminal/launch receipt](evidence/2026-10-16/emformer-terminal-and-scratch-continuation-v1.json),
[selection/context evidence](evidence/2026-10-16/stream-context-and-curriculum-preflight-v1.json).

Scratch LR control completed3000additional updates in1444.55s, peak86.0MBallocated
GPU; total10180updates from fresh initialization. Best observed devCER82.12%
at2000; original mean-loss selector chooses750/CER85.46%, separately measured.
Latest and loss-selected received replays both0%coverage/precision, all42missed,
3.602/1.202s wrong display. Latest CPU serviceP95 .0988s, zero queue, RTF .1314;
concurrent new GPU fit/CPU diagnosis, not isolated/capture latency. Fixed16text+
16gap train/dev CER84.83/81.50%, still underfit. Real/reversed textCTC2.813/2.869
and2.878/3.073; weak temporal interaction. Oracle original vocals do not rescue
this current model consistently; cleaner-input training remains a hypothesis.
[Control terminal and paired launch](evidence/2026-10-16/lr-control-terminal-curriculum-launch-v1.json).

Studio curriculum completed3000additional updates in1398.74s,86.0MBGPUallocated;
lastdevCER82.87% versus82.77%control. Frozen jam01 replay0%coverage/precision,
3.421sincorrect display/all42missed. No meaningful benefit; do not repeat this
input-only experiment. Full source/weights/evidence preserved.

New **2,071,593-parameter phone CNN/GRU** keeps the spectral trunk/state/20msgrid
but all learned weights start fresh. Human frame phone cross-entropy plus.1voice
BCE replaces weakly localized character CTC.40outputs =39phones+annotatedsilence;
silence is **not CTC blank**. Train-only frequency weights; no pretrained acoustic
component/previous character/probe warmstart. Classification is not highlighting.
Real CPU four-example update finite,12tests pass. Fresh random acoustic30.72s
probe P95CPU14.83ms/GPU6.37ms, CPUqueue0; GPUcoldmaximum.444s/queue.204s,
8768retainedfloat32elements. Excludes tracker/capture/transport/endurance.

Dense-phone HMM now matches supplied lyric pronunciations with optional silence,
train-only dwell/priors and received-only recovery; repeated lines abstain after
ambiguous seeks.21combined source/model/overlay/HMM/replay contracts pass.
Frozen750phone checkpoint jam01:9.90%coverage/**7.02%all-display precision**,
39/42unacquired,77.27sfalsegap display. Not a baseline improvement at matched
precision. CPU serviceP95 .0861s, warm queue0/coldmax3.780s; concurrent GPU,
no capture/transport. Whole received1250controls: sampled two dev singers56–57%
raw voiced-phone accuracy;16pure dev music clips93.6%voice-positive frames.
No clear long-history failure, strong instrumental-domain failure. Default frozen
retracking matches all1011line decisions; likelihood diagnostic99.1%positive,
so no null-threshold sweep justified. [Design](../experiments/streaming-pilot/PHONE_DESIGN.md),
[frozen replay/preflight](evidence/2026-10-17/phone-hmm-and-background-plan-v1.json).

Older strongest NUS weighted-forward v10 has five exposed-regression coverages
53.10/69.08/80.93/68.06/73.10%, all-display precision55.51/65.99/68.04/59.26/58.91%,
35.4–56.4s false gap display. Still fails gates; runtimes historical.
[Frozen rescore](evidence/2026-10-16/weighted-forward-all-display-v1.json).
No acceptance gates or display thresholds relaxed.

## Tracker, context and integration

Periodic same-window local/global recovery and partial-line priors repair a
confident wrong-path failure: perfect-character control old0/new1 recovery at4.08s.
Same-weight learned-model pairs still fail. Exact saved received emissions allow
tracker diagnosis; default retracking preserves all1011 line decisions, with
reused acoustic costs and newly timed tracking explicitly simulated.
[Repair receipt](evidence/2026-10-16/tracker-recovery-and-continuation-v1.json).

Long cached/parallel encoder test now covers80 blocks/12.8s with bounded state.
Frozen whole-song versus8s-primed windows gave100% greedy-frame agreement on22
Moss sections; does not support a cache mismatch there. Moss has only three
repeated ah-pattern texts,50letters over174s, so it is an ambiguous lexical
tracking diagnostic. Preserve it. A second dev song yields9.19% coarse-section
coverage /25.85% section-time precision. **These are not sung-line gold or feature
acceptance scores.** Coarse section boundaries include pauses/multiple lines.

Opt-in experimental CPU helper connects actual tabCapture→240msPCM→authenticated
loopback→cached model/tracker→extension rendering. Pause/seek/track change/reset,
old-response rejection and480ms expiry tested. Provider timestamps and completed-
recording cache remain separate. Controlled Chromium fixture:13 real model packets,
all abstained; not Spotify catalog accuracy. Nonempty display/expiry tests inject
envelopes separately. Full extension suite93passed/3opt-in skipped; explicit capture
test passed. Python29 focused tests passed, plus latest10 encoder/curriculum/parent
tests (including long context). [Integration receipt](evidence/2026-10-16/live-stream-integration-v1.json).
[Local helper instructions](../experiments/streaming-pilot/STREAMING_HELPER.md).

Dense-phone model/statistics now have an explicit helper path through the same
session controller; source/data hashes checked before capture, pronunciations
recorded locally.15model/session/HTTP/replay tests pass together, including the
real40-class random-fixture model, pause/seek/resume and no-cache contracts.
This is additional plumbing evidence, not useful phone-model accuracy.

## Owned jobs and next actions

**Only heavy GPU job: PID9320 / exec29648, wrapper30444.**
Output: experiments/streaming-pilot/results/nus-phone-ce-scratch-v1.
Fresh weights,36human-phone training recordings/9singers;88fixeddevelopment crops
from11recordings/3singers. Initial dev voiced-phone accuracy .733%, mean loss3.7645.
At2250updates dev voiced-phone accuracy53.94%; best observed55.19%at1750.
Frame-supervised4s crops,8s no-grad causal priming,4microbatch,AdamW3e-4,
100stepwarmup/cosinedecay/clip5/FP32. Fit bounded4000updates/2400s/workdeadline.
Command (separate option/value tokens):

~~~
experiments/lyrics-alignment/.venv/Scripts/python.exe -X utf8 experiments/streaming-pilot/train_phone_ce.py
--corpus experiments/streaming-pilot/results/nus48e-corpus-v1
--audit experiments/streaming-pilot/results/nus48e-corpus-audit-v1/audit.json
--output experiments/streaming-pilot/results/nus-phone-ce-scratch-v1
--steps 4000 --eval-every 250 --max-seconds 2400 --deadline 1792288800
~~~

Do not edit sources in its contract, including train_phone_ce.py,phone_model.py,
nus48e.py,nus48e_corpus.py,mel_model.py,incremental_model.py,model.py,data.py.
Cooperative stop: stop-request.json inside output saves state/reason, not a Goal pause.
All older fits, source acquisition/audits and runtime preflight terminal. At05:47Z
no Python processes remained; current fit launched only afterward. About14.6GiB
free. No other heavy GPU job queued/live. Prior observations/timeouts never used
as grounds to restart a live job.

Inspect250/1000and terminal human-phone learning, especially voiced classes and
silence errors. Implement supplied-lyric phone tracking with explicit silence
semantics, measured received availability and seek/repeat recovery. A successful
clean frame classifier still needs polyphonic robustness and highlighting proof.

Prepared next serial fit:`train_phone_background.py`, fresh
`results/nus-phone-background-scratch-v1`, same4000updates/eval250/2400scap,
corpus/audit/seed/LR/crop RNG/labels/clean-dev selector. Add
`--backgrounds experiments/streaming-pilot/results/musdb-instrumental-train-v2`.
717candidate four-second clips from58training songs, author no-singing sections with300ms
margins and quiet original studio vocals.149clips from16dev songs stay separate,
artists disjoint. One microbatch clean; three overlay+5/0/-5dB music relative to
max(cropRMS,.015), same scalar across prefix/target. Separate augmentation RNG;
targets/clocks unchanged. Relative source residual check excludes9clips whose
max original-vocal frame RMS exceeds2%music RMS:708accepted training clips.
Updated`results/phone-background-real-preflight-v2` four-example CPU step passes,
no warmstart. Old preflight/diagnostics remain frozen at their earlier clip policy.
**Do not launch until PID9320/exec29648 terminal**; no overlay job live/queued.
Background train-v1 failed on Windows atomic replace; partial files preserved,
external-stop.json authoritative. Completed v2 retries transient metadata writes
and reuses hash-verified clips. Whole CPU diagnosis exec19833 complete at
`results/phone-received-diagnosis-early-v1`. No paid compute needed.

Evaluate actual first-listen output before extending. Keep data-input, acoustic
and tracker changes distinct. Diagnose remaining failures before scaling;
nested25/50/74 and roughly200-song expansion remain unfinished. No more blind
blank-bias/display-threshold trials. A useful converged comparison, untouched
artist-held-out evaluation and real Spotify highlighting quality remain outstanding.

Old listening servers stopped by the interruption (noPythonprocesses at05:47Z).
Their8794/8795/8796 assets/exports/progress remain preserved; owner MUSDB review
complete. Previous chat stays paused.
