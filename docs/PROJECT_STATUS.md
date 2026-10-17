# Spotifixer current work period

Updated2026-10-17T06:43Z. **Feature incomplete; paired phone-background fit running.**
Native Goal ACTIVE (confirmed06:20Z); previous chat remains paused.
Start2d7b623; authority [AGENTS.md](../AGENTS.md).

- Deadline **October17 2026 22:00 Toronto = October18 02:00Z,1792288800**.
  Preserve a resumable checkpoint then; unfinished is not success.
- One agent/one heavy GPU job. Old storage caps removed;14.1GiB free at06:22Z.
  Laptop sufficient. No paid run, upload, push or rollout. Cloud needs approved
  maximum charge and total ceiling before its first paid run.
- Scratch is primary; pretrained comparison remains required, neither must win.
  Preserve code/audio/weights/receipts. [SOFA closure](PROJECT_STATUS_20261016_SOFA_CLOSED.md),
  [00:20 history](PROJECT_STATUS_20261017_0020.md),
  [02:02 history](PROJECT_STATUS_20261017_0202.md),
  [06:23 preserved checkpoint](PROJECT_STATUS_20261017_0623.md).
  Historical commands are not current authority.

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

**Only heavy GPU job PID17600 / exec94254 / wrapper18176**, output
experiments/streaming-pilot/results/nus-phone-background-scratch-v1.
Fresh same weights/crop RNG/labels/loss/LR/clean-dev selector as clean control.
Separate augmentation RNG:1of4samples bit-exact clean,3overlay+5/0/-5dB music
relative to max(cropRMS,.015), same scalar across prefix/target. Manual phone
targets/clocks unchanged. Initial dev metrics bit-exact to control.
At3750updates; still running. No useful highlighting benefit established.

~~~
experiments/lyrics-alignment/.venv/Scripts/python.exe -X utf8 experiments/streaming-pilot/train_phone_background.py
--corpus experiments/streaming-pilot/results/nus48e-corpus-v1
--audit experiments/streaming-pilot/results/nus48e-corpus-audit-v1/audit.json
--backgrounds experiments/streaming-pilot/results/musdb-instrumental-train-v2
--output experiments/streaming-pilot/results/nus-phone-background-scratch-v1
--steps 4000 --eval-every 250 --max-seconds 2400 --deadline 1792288800
~~~

Do not edit its hashed sources: train_phone_background.py,phone_background.py,
train_phone_ce.py,phone_model.py,nus48e.py,nus48e_corpus.py,mel_model.py,
incremental_model.py,model.py,data.py. Same output/options resumes optimizer/RNG,
including separate augmentation RNG. stop-request.json cooperatively saves state;
not a Goal pause. Clean control exec29648/PID9320 exited0 before this launch.
All CPU replays/diagnoses complete, including paired750 and oracle-input checks.
Old listening servers stopped;8794/8795/8796 assets/exports/progress preserved.

Continue fit; compare fixed-mixture hashes/metrics against
results/phone-mixture-clean-selected-v1 and freeze selected/terminal song replays
with the same HMM/statistics. Judge actual precision/coverage/gaps/recovery/latency,
not lower training loss. Real-mixture adaptation code is prepared separately:
phone_sequence.py / phone_sequence_corpus.py / train_phone_sequence.py retain
dense human-phone CE and add canonical phone CTC from actual human-author MUSDB
words. Separate learned sequence blank, unchanged dense silence output. This is
own scratch lineage and changes data/objective; not an initialization ablation.
Six tests pass: parent/packet/future/priming parity, separate blank gradients,
numeric/infeasible quarantine, bit-exact dense export and empty/short CTC scaling.
CPU preflight exposed9s "uh uh" with just2canonical sounds: per-phone loss176.94
dominated gradients. Per-frame normalization for both text/gaps brings this to
.7896 and preclip gradient norm567.14→7.206 on the same four examples. Labels
and source times unchanged; original preflight preserved. New pipeline has1889
accepted sections/73train songs,160fixed dev sections. This is still not exact
phone timing supervision on mixtures. [Scoped implementation/preflight receipt](evidence/2026-10-17/phone-real-mixture-sequence-preflight-v1.json).
No GPU adaptation launched; inspect initial behavior before extending it.
No blind threshold/blank-bias trials or collecting thousands. Data scaling,
useful scratch/pretrained comparison, untouched artist-held-out evaluation and
real Spotify highlighting quality remain unfinished. Previous chat stays paused.
