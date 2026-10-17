# Spotifixer current work period

Updated2026-10-17T07:19Z. **Feature incomplete; native Goal ACTIVE.**
Automatic continuation restored ACTIVE, verified07:18Z after the short07:17Z
usageLimited observation. Preserve that history; no reset credit was consumed.
The same owned100update dense-path pilot is live, not restarted. Morning wake-up
remains a fallback and inspects actual status before resuming. Previous chat
remains paused. Latest implementation/evidence checkpoint1084307.
Start2d7b623; authority [AGENTS.md](../AGENTS.md).

- Deadline **October17 2026 22:00 Toronto = October18 02:00Z,1792288800**.
  Preserve a resumable checkpoint then; unfinished is not success.
- One agent/one heavy GPU job. Old storage caps removed;13.48GiB free at06:51Z.
  Laptop sufficient. No paid run, upload, push or rollout. Cloud needs approved
  maximum charge and total ceiling before its first paid run.
- Scratch is primary; pretrained comparison remains required, neither must win.
  Preserve code/audio/weights/receipts. [SOFA closure](PROJECT_STATUS_20261016_SOFA_CLOSED.md),
  [00:20 history](PROJECT_STATUS_20261017_0020.md),
  [02:02 history](PROJECT_STATUS_20261017_0202.md),
  [06:23 preserved checkpoint](PROJECT_STATUS_20261017_0623.md).
  [07:16 preserved checkpoint](PROJECT_STATUS_20261017_0716.md).
  Historical commands are not current authority.

Owner requested a reset wake-up while asleep. Native one-time thread heartbeat
`spotifixer-morning-resume` ACTIVE for **October17 06:55Toronto**, four minutes
after stated06:51reset. Current chat only, previous chat remains paused. It checks
actual jobs/Goal/checkpoints before resuming, avoids duplicate work, preserves
22:00deadline and disables itself after handling. Requires laptop awake/Codex
running for local execution; cannot override account limits. At07:08Z account
reported five-hour1%used/weekly92%used. No reset credit consumed. The owner
explicitly authorized this wake-up; no other account change was made.

## Data and supervision

Human-author MUSDB sections: **74train songs/50artists,16dev songs/10artists**.
4.643h training music,2.480h transcribed vocal sections;1254text+635gap crops.
Coarse3–12s sections are not exact sung-line boundaries. Original studio-vocal
energy is an optional weak activity target; inference receives mixtures.
Owner approved12prepared checks across6recordings, zero issues. Fixed hashing/
representative sections, not first12 or uniform segments. [Scoped actual report](evidence/2026-10-16/musdb-owner-spotcheck-v1.json);
no invented per-field verdicts or whole-corpus certification. Do not ask again.

Corpus: experiments/streaming-pilot/results/musdb-corpus-v1, manifest SHA256
3eac357f6681b57adc53a3dddad1356654033454f6ba057e5d16a4382f7a9b7e.
Artist split fixed before labels; official test payloads stay zipped/unopened,
test word/lyric references not downloaded. Unknown artist aliases remain a risk.
MulJam200quarantined/preserved; inspected metal charts regression; tiny exact
UltraStar supplement kept. DALI access pending owner request, no files acquired.

Separate NUS-48E supplement: original author sung phones manually labeled and
cross-checked; spoken automatic annotations excluded.48performances/20compositions/
12singers,1.093GBoriginals+219MBPCM.9train/3dev singers fixed before payloads.
Original24bit stereo/16bit mono decoded explicitly; clocks verified. Original
times retained, ambiguous/unknown/zero-phone frames masked. Physical activity
checks onall48 plus4visually inspected plots found ADIZ-09 offset candidate2.88s
globally/in all thirds; quarantined without shifting timestamps. **36train and
11accepteddev recordings**, compositions overlap; not final test or human listening
certification. Research-only README/citation terms retained.
[Source/gradient/runtime receipt](evidence/2026-10-17/nus-human-phone-source-and-fit-v1.json),
[source provenance](research/HUMAN_TIMED_SOURCES.md).

Backgrounds: author no-singing MUSDB sections,300ms margins, strict quiet original
studio-vocal screen.717training candidates from58songs; relative residual cap
maxvocalRMS<=.02musicRMS leaves**708accepted**.149dev candidates from16songs leave
**146accepted**, artists disjoint. All source clips preserved. No separator,
ASR or teacher labels. Failed train-v1 Windows atomic-write attempt preserved
with external-stop.json; completed train-v2 retries transient metadata replacement.

## Models and actual first-listen evidence

Original windowed code/weights and raw-CNN attempts frozen. Raw scratch and narrow
CNN-kernel initialization controls failed; not convergence-limit findings.
Spectral character scratch2.069M reached10180updates; full speech Emformer63.64M
completed2000. Architecture/data/context/grid/objective differences are declared.

| Frozen jam01 received replay | Correct coverage | All-display precision | Unacquired lines |
| --- | ---: | ---: | ---: |
| Older NUS weighted-forward v10 |53.10%|55.51%|13/42|
| Own character CTC continued10180 |0%|0%|42/42|
| Speech Emformer, mean-loss800 |0.405%|19.06%|42/42|
| Speech Emformer, best-CER1900 |0.516%|4.48%|42/42|
| Own dense phones, mean-loss1250 |3.491%|2.598%|40/42|
| Own dense phones, terminal4000 |3.374%|2.356%|41/42|
| Own phones +music overlays, selected3250 |6.939%|7.332%|38/42|
| Own phones +music overlays, terminal4000 |8.496%|8.956%|38/42|
| Own phones +real-mixture CTC, early250 |4.257%|4.571%|40/42|
| Own phones +real-mixture CTC, early1000 |7.924%|9.244%|38/42|

Already exposed regression, not final test. References enter only after prediction
logs freeze. Native-vsPCM16 resampling differs by<=1LSB, declared. Different
architectures/data/checkpoints, not initialization-only comparisons or matched-
precision wins. All models fail useful highlighting. Gates/denominators unchanged.
[Older five-song rescore](evidence/2026-10-16/weighted-forward-all-display-v1.json),
[pretrained fit](evidence/2026-10-16/emformer-terminal-and-scratch-continuation-v1.json),
[phone terminal/paired launch](evidence/2026-10-17/phone-clean-terminal-overlay-launch-v1.json).

Fresh phone model: **2,071,593parameters**, fixed mel/energy +causal CNN/3uniGRU,
20ms frames/25ms window, bounded cached state. Human phone CE+.1activity BCE;
40outputs=39sounds+annotatedsilence, **not CTC blank**. All learned weights fresh.
Clean fit completed4000updates/1810.44s/69.26MBallocated GPU. Lastdev voiced-phone
accuracy54.70%; original mean-loss selector chooses1250 (54.68%), best observed
voiced accuracy56.43%at2750. Classification is not highlighting.
Studio-input character curriculum earlier showed no benefit; preserved, not repeated.

Dense-phone HMM uses supplied lyric pronunciations, optional silence, train-only
dwell/priors and CE-weight correction. Received-only periodic recovery; ambiguous
repeated lines abstain after seeking. No timing/duration oracle. Early750replay
9.90%coverage/7.02%precision and77.27s false gap display exposed music-as-singing.
Whole received clean dev samples retain56–57%raw phone accuracy; pure dev music
93.6%voice-positive frames. A unigram-null diagnostic is positive99.1%, no useful
gate sweep justified. [Design](../experiments/streaming-pilot/PHONE_DESIGN.md),
[early frozen evidence](evidence/2026-10-17/phone-hmm-and-background-plan-v1.json).

Final selected/terminal phone replays falsely display73.42/72.42s of89.37s gaps.
Terminal CPU replay packet latencyP95 .0754s, warm queue0, coldmax3.285s; concurrent GPU/CPU work,
no capture/transport, no isolated speedup claim. Fixed synthetic dev mixtures use
88crops+146dev backgrounds with exact input hash chains. Clean-selected1250
CE-corrected phone accuracy54.27%clean,29.04/20.71/14.60%at+5/0/-5dB profiles;
voice false positives on labeled silence2.33/72.18/81.44/90.13%. Offline acoustic
diagnosis only, not natural-song or first-listen success.

Paired750 checkpoints use bit-identical88dev inputs at every music profile.
Overlay training lowers false singing at0dB90.31%→11.91%, but sound accuracy
20.96%→18.88%. Jam01 correct coverage9.90%→2.66%, display precision7.02%→4.33%,
gap display77.27s→34.10s and abstention9.42%→60.73%; no useful quality gain.
Oracle supplied-phone phrases ononeclean dev performance give86.34%coverage/
97.53%precision with human frames,83.44%/84.99%with real received model sounds.
Ordinary author words on exposed musdb29 yield59.59%/94.18%coarse-section scores
from original studio vocals versus8.79%/7.23%from the mixture. Oracle phone
partitions/stems are unavailable product inputs; coarse sections are not exact
sung-line gold. These narrow diagnostics support mixture-domain failure, not a
universal tracker validation. RMS ranges overlap; no AGC/gain sweep justified.
[Frozen inputs/outputs and scoped findings](evidence/2026-10-17/phone-mixture-oracle-diagnosis-v1.json).

Paired overlay fit completed4000updates/1422.91s/69.26MB GPU; original clean-loss
selector chooses3250. Fixed input hashes match the clean control at every profile.
Corrected sound accuracy56.74%clean,46.23/38.55/29.46%at+5/0/-5dB; false singing
on manual silence1.44/10.96/19.87/29.67%. This is an acoustic robustness gain,
but selected/terminal jam01 still fail badly (table). Selected43.27s false gap
display, CPU P95 .0615s/warm queue0/coldmax2.194s; concurrent work, no capture or
isolated speedup claim. [Frozen terminal evidence](evidence/2026-10-17/phone-overlay-terminal-v1.json).

## Integration and checks

Opt-in experimental tabCapture→240msPCM→authenticated loopback→model/tracker→UI
path exists. Pause/seek/reset, old-response rejection and480ms expiry tested;
provider timestamps and completed-recording cache remain separate. Controlled
Chromium fixture had13actual model packets, all abstained; no Spotify catalog
accuracy claim. Synthetic nonempty envelope tests are separate.
Extension93passed/3opt-in skipped; explicit capture test passed historically.
Phone path now validates checkpoint/statistics snapshots and records pronunciations.
15model/session/HTTP/replay tests pass together;21acoustic/data/HMM tests passed,
plus updated background source-guard tests. Random-fixture lifecycle tests prove
plumbing, not learned quality. [Helper instructions](../experiments/streaming-pilot/STREAMING_HELPER.md),
[integration receipt](evidence/2026-10-16/live-stream-integration-v1.json).

## Owned jobs and next action

**Only heavy GPU job PID41472 / exec2373 / wrapper4500**, output
experiments/streaming-pilot/results/nus-phone-mixture-path-scratch-v1.
Completed sequence-stage history below (preserved, not current dense-path code):
continued own scratch overlay-selected3250 weights with a separate CTC blank.
Four-example accumulation: clean manual NUS frame CE, overlaid NUS CE and two
actual human-author MUSDB phone-sequence CTC sections. Canonical pronunciations
are not manually timed phones.1889accepted sections/73train songs,160fixed dev.
Data/objective change, not initialization ablation. No external acoustic weights.
Seven tests pass: parent/export bit equality, packet/future/priming parity,
separate blank gradients, text feasibility, CTC scaling and strict resume guards.
CPU preflight's9s "uh uh" with2sounds exposed excessive per-phone loss weighting;
per-frame scaling brings this crop176.94→.7896 and norm567.14→7.206, labels intact.
[Preflight receipt](evidence/2026-10-17/phone-real-mixture-sequence-preflight-v1.json).

Original v1 completed250updates/152.35s/85.47MB GPU then checkpointed for review.
Clean phone accuracy56.39%→52.63%, sequence PER95.97%→97.08%, blank97.99%→99.34%.
Lower sequence loss is not recognition success. Early jam01 export also fails
(table),36.64s false gap display. Pipeline-normalized means are not gold timing.
The1000review found55.31%clean phone accuracy,96.0%mixture phone error,
99.22%blank; actual jam01 still fails(table),29.94s false gap display. Unchanged
control completed2000 at846.55s cumulative,56.20%clean sounds,96.68%sequence PER,
99.45%blank. Actual jam01 5.941%coverage/7.000%precision,38missed,31.91s false gaps.
The12training-crop875checkpoint diagnostic has sequence/dense trunk gradient
ratio.125; CTC alone.08246, weak activity contributes too. Raw gradients are
not AdamW update magnitudes or a population estimate. One CTC-only coefficient4
arm now continues from the same frozen1000state, unchanged activity/frame losses
and unweighted dev selector. Unit coefficient exactly reproduces old loss/all
parameter gradients;4xblank gradient, activity gradient unchanged. Actual initial
candidate matches model/optimizer/both sample RNGs/Torch CPU+GPU RNGs and all
dev metrics bit-for-bit. Control and arm both1000→2000 updates, completed.
[Review/diagnosis](evidence/2026-10-17/phone-sequence-1000-review-v1.json),
[paired starting-state verification](evidence/2026-10-17/phone-CTC-balance-start-v1.json).

Coefficient4 did not help: final sequence PER96.68%→98.31%, blank99.45%→99.79%,
received jam01 coverage5.941%→5.283%, precision7.000%→5.945%, missed38→39 and
false gap display31.91s→35.56s. Dense clean sounds56.20%→56.55%does not rescue
product quality. All8logged row/LR pairs and final RNG/optimizer step counters
match. [Frozen paired result](evidence/2026-10-17/phone-CTC-balance-terminal-v1.json).
Do not launch more coefficient/blank-bias trials on this evidence.

Current pilot instead sums complete dense-phone/silence paths through the human
author words, using the runtime topology and training-only NUS dwell statistics.
No CTC sparse-peak head. Starts from own original overlay-selected3250 parent;
same frame CE/mixture rows and weak activity, new objective/new AdamW moments.
Canonical phones/latent paths are not manually timed mixture gold, and no path
is exported as labels. Three independent tests pass: scalar complete-path
enumeration, finite-difference gradients, unreachable-state NaN prevention,
repeated phones and silence. CPU4example preflight5.46s, norm6.57, losses
1.934/1.449/2.058/1.998. Initial GPU100update runtime/retention/quality review
before extending. Initial full dev check completed40.998s; clean sounds56.39%
exactly match the parent, mixture path loss1.79418. GPU275MiB total observed;
not a training peak or isolated speed claim. Test payloads remain sealed.
[Scoped dense-path preflight](evidence/2026-10-17/phone-dense-path-preflight-v1.json).

Resume guard rejected tuple-vsJSON-list labels before more updates. Repaired in
an explicit v2 fork; v1/source/receipts remain unchanged. Actual initial v2 saved
state matches v1 tensors, optimizer, both sample RNGs and Torch CPU/GPU RNGs
bit-for-bit. Strict guards still reject changed data/model/loss/schedule sources.
[Repair/state verification](evidence/2026-10-17/phone-sequence-resume-repair-v1.json).

~~~
experiments/lyrics-alignment/.venv/Scripts/python.exe -X utf8 experiments/streaming-pilot/train_phone_paths.py
--parent experiments/streaming-pilot/results/phone-background-terminal-v1/selected.pt
--statistics experiments/streaming-pilot/results/nus48e-phone-statistics-v1.json
--corpus experiments/streaming-pilot/results/nus48e-corpus-v1
--audit experiments/streaming-pilot/results/nus48e-corpus-audit-v1/audit.json
--backgrounds experiments/streaming-pilot/results/musdb-instrumental-train-v2
--mixtures experiments/streaming-pilot/results/musdb-corpus-v1
--review docs/evidence/2026-10-16/musdb-owner-spotcheck-v1.json
--train-rows experiments/streaming-pilot/results/nus-phone-mixture-sequence-scratch-v2/train-phonetic-rows.json
--dev-rows experiments/streaming-pilot/results/nus-phone-mixture-sequence-scratch-v2/dev-phonetic-rows.json
--output experiments/streaming-pilot/results/nus-phone-mixture-path-scratch-v1
--steps 2000 --eval-every 100 --stop-after 100 --max-seconds 2400 --deadline 1792288800
~~~

Do not edit sources listed in this run's contract while it lives. Same output/
options restore optimizer/RNG. stop-request.json checkpoints; not a Goal pause.
Background PID17600/exec94254 and v1PID17996/exec75228 exited0 before v2 launch.
Control PID26904/exec74016 exited0 before arm launch. CPU probes/replays complete;
Coefficient4 PID7492/exec54402 exited0 before dense-path launch.
original failed restart exec25319 exited1 with no
updates. Export snapshots checkpoints before reading/hashing, removes only the
training blank, retains full stage provenance. Current export is still dense
silence semantics, not CTC inference or calibrated correctness after joint loss.
Old listening servers stopped;8794/8795/8796 assets/exports/progress preserved.

Measure dense-path100update runtime/retention and received replay before extending.
Keep unchanged
HMM/statistics/scoring as the first comparison and separate any tracker changes.
No blind threshold/blank-bias trials or collecting thousands. Data scaling,
useful scratch/pretrained comparison, untouched artist-held-out evaluation and
real Spotify highlighting quality remain unfinished. Previous chat stays paused.
