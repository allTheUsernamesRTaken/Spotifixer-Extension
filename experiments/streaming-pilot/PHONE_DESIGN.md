# Direct human-phone acoustic experiment

The character CTC fits barely learned words. The separate NUS-48E supplement
provides original human phone intervals, so the same small cached CNN/GRU can
learn sounds directly. All learned weights start fresh. Fixed spectral processing,
the20ms frame grid and packet/full parity stay explicit. The40outputs represent
39phones and silence; silence is not a CTC blank. Unknown/overlapping frame
targets are excluded, and one recording with a2.88s offset candidate is quarantined.
The36train/11dev recordings have disjoint singers but overlapping compositions.
This is a small acoustic supplement, not a claim of48unique training songs.

`phone_alignment.py` maps supplied lyric words to cached CMU pronunciations,
falling back to cached text-only G2P. The first pronunciation is a limitation.
The graph alternates phone and optional silence states. A phone can repeat,
advance through silence or move directly to the next phone, including an identical
adjacent phone. Mean dwell probabilities and class priors come only from training
annotations. No song timestamps, total duration or future audio guide progress.
Weighted-CE class factors are undone before Bayes prior correction for likelihoods.

The graph holds a forward distribution over possible positions. Recent matched
phone evidence, voice and line mass gate display; conditional mass is not
calibrated correctness. A periodic four-second comparison tests local versus
global positions using the same received observations. Seeking clears audio and
tracker state. Identical repeated lines remain ambiguous after global seeking;
distinctive context must localize an occurrence before displaying it. No guessed
time selects a chorus. Independent path enumeration tests the recurrence.

`replay_phone.py` snapshots own checkpoints, pronunciations, statistics and source,
processes240ms packets including the final tail, and measures cold readiness,
acoustics, tracking and queue. References enter the unchanged evaluator only
after prediction logs freeze. Cached emissions permit paired tracker diagnosis.
This is received replay, not live-browser proof or a completed timestamp cache.

Early750-update jam01 results:9.90%coverage at only7.02%all-display precision;
77.27s false display during89.37s of gaps. Instrumental intro median singing
probability.967 exposes a domain problem. No quality promotion or threshold
relaxation follows from the larger displayed coverage.

The next paired input experiment keeps fresh initialization, NUS crop RNG,
original labels/times, optimizer, learning-rate schedule and clean-dev selector.
Only training PCM changes: three of four samples receive music overlays, one
remains bit-exact clean. Backgrounds are human no-singing MUSDB training sections,
with300ms margins and a strict quiet-original-vocal energy screen. Backgrounds
from development artists are kept separate for diagnosis. No model generates
these labels or separates audio. Peak scaling and a target-RMS floor are declared
training augmentation, never inference normalization. A separate augmentation
RNG preserves the paired example sequence. This tests input robustness, not
dataset size or initialization. Pure classification still cannot prove the
requested first-listen feature.

Before the paired fit, a source-only residual check also excludes clips whose
maximum original-vocal frame RMS exceeds2%of the music crop RMS. Quiet absolute
energy alone could be amplified by the overlay. Nine of717candidate training
clips are excluded; all source files remain preserved. The updated four-example
CPU preflight confirms the same foreground crop RNG/targets and finite gradients.

The experimental helper now accepts these own dense-phone checkpoints with
`--phone-statistics`. Model and statistics are snapshotted/validated before
capture; the same session controller clears cached acoustic and phone-HMM state
on seeks, pauses and dropped packets. Per-session pronunciation/statistics
provenance stays local. One real40-class model lifecycle test and the existing
HTTP/session contracts pass together; random-fixture model responses establish
plumbing only. No ordinary-listening or live Spotify quality claim follows.

The fixed750 comparison reduces instrumental false singing but loses correct
sound recognition and received lyric coverage. Separate oracle-input checks show
that the same tracker can follow one clean phone transcript and one development
song's ordinary words from its original vocal stem; the actual mixture still
fails. These are exposed diagnostics, not exact sung-line/product validation.
Source level ranges overlap, so an inference AGC is not established as the fix.

`phone_sequence.py` prepares a targeted real-mixture adaptation. It retains the
40dense sound/silence scores and adds a separate learned CTC blank. Sequence
scores reuse the39sound outputs but omit dense silence. Human-author MUSDB
words receive documented canonical pronunciations, without invented phone times.
Training retains clean/overlaid manually timed NUS frame CE as an anchor. The
original co-packaged vocal signal may supervise activity through the existing
weak proxy, but real mixtures are the input. This changes data and loss within
our own scratch lineage; it is not an outside-pretraining or architecture win.

The training-only blank can be removed with `export_phone_sequence.py`: every
dense tensor is retained bit-for-bit and the complete adaptation contract is
stored. CE calibration may change under the joint loss and is not presumed.
Same received HMM/scoring must establish any actual benefit. Parent/export,
future-exclusion, arbitrary packet boundaries, priming and separate-blank
gradient checks pass. CPU preflight exposed excessive per-phone loss weighting
of a9s "uh uh" section. The new CTC loss averages over output frames for text
and gaps, retaining its labels and clocks; the four-example gradient norm drops
567.14→7.206. Both preflights stay frozen. This is loss scaling, not a new quality
result. Initial GPU behavior must be measured before extending its budget.

The real-mixture pilot still shows nearly all-blank CTC output after1000updates.
Dense sound recognition survives, so a training-only gradient check separates
the competing objectives: on12fixed crops the sequence/shared-trunk mean norm
is.125of the dense norm; CTC alone is.08246. This tiny raw-gradient sample is
not an AdamW update estimate or a universal explanation. One paired continuation
tests CTC coefficient4, preserving the weak activity coefficient.1 and frame CE.
Both arms start from exactly the same1000update tensors, optimizer moments and
sampling/Torch RNGs; the3000update LR schedule and unweighted development selector
stay fixed. Unit-coefficient loss/all gradients equal the original implementation
bit-for-bit, and coefficient4 changes blank gradients while preserving the
activity-head gradient. This is a loss-balance experiment, not data scaling.

The coefficient4 trial failed the intended test: same-parent2000update received
coverage/precision5.94%/7.00%→5.28%/5.94%, more false gap display and blank-dominated
sequence error. All logged crop/LR pairs, final sampling/Torch RNGs and optimizer
step counters match. No further coefficient sweep follows.

`phone_hmm_loss.py` instead optimizes a dense sequence objective. It sums complete
paths through the39sounds and annotated silence with the existing runtime graph
and training-only dwell probabilities. Dense posterior correction undoes class
weights; no Bayes-prior division is used in this normalized training probability.
Every supplied phone must be consumed, ending in the last phone or final silence.
The actual boundaries remain latent; they are not exported or certified as gold.
An empty human no-singing section supervises dense silence directly. This matches
continuous frame CE more directly than a separate sparse CTC output, but is a
testable design hypothesis, not a proven cause of the failed fit.

Independent scalar path enumeration and finite-difference gradients pass, including
identical adjacent sounds. Exact unreachable states stay at negative infinity
without NaN derivatives or fake finite paths. Original source times and words
remain unchanged. CPU four-example preflight takes5.46s with finite norm6.57.
`train_phone_paths.py` begins from the original own overlay-selected3250 parent,
retains the clean/overlaid human frame anchors and tests100GPU updates before
extending. No new learned frontend, outside teacher or test annotations enter.

The100update path pilot exposed a failure of this latent objective: it can lower
loss while assigning most sung frames to dense silence. An activity-head BCE
alone does not constrain the separate phone softmax. `phone_activity_anchor.py`
therefore also supervises the total39sound probability after undoing CE weights,
using the same existing weak original-vocal activity target. It chooses no phone
identity and invents no boundaries. Original clips/times and the unanchored run
stay frozen. Paired100update sample/noise/Torch RNGs match. Sung silence falls
.801→.196, but received coverage4.18%/precision7.18%and41/42missed lines still fail.
The weak target can miss quiet vocals or include bleed/breaths; it is not gold.

`emformer_phone.py` supplies a separate same-architecture initialization control.
Both63.648M arms have identical fresh40phone/voice heads, fixed official speech
normalization constants, native40ms centers,160ms main+40ms real context, cached
attention state and zero dropout. Scratch loads no learned encoder weights;
the comparison arm loads the full cached official speech encoder. Training uses
original human NUS intervals directly at native centers, never rounded20ms
labels. Crops require real right context;77of88fixed development crops qualify.
Same crop/noise RNGs, overlay profiles and learning rates are shared. This
compares encoder initialization within Emformer, not architecture against the
2.072M primary CNN/GRU. Eight-second prefixes retain gradients in this arm.

`replay_emformer_phone.py` receives240ms PCM packets, records actual model/HMM
cost and startup/backlog, and emits no incomplete final blocks or padded future.
It converts the same train-duration geometric dwell policy to40ms. Original
20ms training class priors and the50frame recovery minimum remain disclosed
(2s history at native40ms, versus1s at20ms). References enter only after frozen
prediction logs. Tests establish native masks, train/cached-inference equality,
packet independence, future exclusion, seek/reset and received tail accounting;
none establish learned highlighting quality. Scratch100updates take71.16s and
1.428GB peak GPU, so this bounded pair fits the local laptop without cloud.

A resumed path fit reproduced a TorchScript cached-autodiff failure when
validation creates inference tensors after training. Validation now uses
`no_grad`, with identical loss values and finite training derivatives in a
train-first regression. The explicit source-specific recovery fork preserves
the original run and verifies exact model/AdamW/sampling/Torch RNG restoration;
no training objective or schedule changes. CPU and GPU reproduction checks pass.
Inference exports remove optimizer/RNG payload only; original resumable files
remain. Frozen/stopped memory-mapped inputs avoid materializing discarded moments.

The separately trained sequence head also now has a direct received-runtime
check through `phone_ctc_runtime.py` and `replay_phone.py --sequence-output`.
It consumes the real learned blank plus39sounds, never the dense silence score.
Standard CTC recurrence forbids skipping between identical adjacent phones;
internal blank states retain lyric-line identity, while line-end blanks mark
gaps. Existing received clocks/gates/recovery and repeated-occurrence abstention
are shared. Emissions have identity calibration, without dense CE-weight/prior
or geometric-dwell correction. Library CTC path equality, blank routing and
packet/future/reset contracts pass. Dense retracking explicitly rejects these
CTC emissions. The frozen2000head still yields0%received jam01coverage with
100%abstention under fixed gates; no threshold/bias sweep follows.

The anchored dense continuation likewise fails after500updates:4.84%coverage,
40/42missed and clean-phone51.96%. Spelling-only vocalization sections account
for4.55%of training text duration; that descriptive check does not justify a new
removal/reweighting experiment or establish the main failure. Keep these results
frozen while completing the matched full-encoder initialization comparison.

`train_nus_phone_ctc.py` tests sequence supervision from the original manually
annotated NUS phones. Earlier sequence training used canonical pronunciations of
MUSDB words; the original NUS phone intervals had supervised dense CE only. This
stage continues the own overlay3250 acoustic parent and adds a fresh separate
blank head. It retains frame CE/activity BCE and the four original music profiles.
It uses no external acoustic weights or MUSDB vocal/text labels. Shared sound
logits make this a test of joint frame/sequence learning, not a guaranteed cure
for the prior blank collapse.

`nus_phone_sequences.py` keeps original interval order, adjacent identical sounds
and original times. Unknown/ambiguous centers, source gaps/overlaps and tiny
partly clipped edge phones exclude that crop's CTC loss; masked frame CE remains.
An original silence-only crop has an empty sequence and trains blank. Fully
contained short phones remain labels even without a frame center. The blank
intercept is a disclosed training-only token-density heuristic. Source checks
accept243/288deterministic train crops and63/88dev crops; seven target/actual-model
gradient tests pass. This is implementation evidence, not listening certification
or quality. After the full-encoder pair, review a bounded300update pilot against
manual-phone error, dense accuracy and the unchanged received runtime before
extending. NUS singer-held-out development still overlaps compositions.

CTC display has an explicit separate control: `--ctc-end-blank-line previous_line`
retains the preceding line through trailing blanks; `gap` preserves the original
baseline. CTC blank denotes no emitted label, not acoustic silence ([Graves et
al.,2006,§3.1/Fig.1](https://www.cs.toronto.edu/~graves/icml_2006.pdf)). Voice and
recent-phone gates remain unchanged. This changes only blank-state line identity,
not paths, recurrence, emissions or confidence thresholds. Exact path/mass equality
and a synthetic sung-tail→silence test pass. Long tails beyond the existing
recent-phone hold may still abstain, and false voice activity remains a risk.
No learned quality gain is established; keep initialization, supervision and this
tracker effect separate. The older collapsed head still has no passing recent-
phone evidence, so this display policy alone cannot repair that measured failure.

The direct manual-phone shared-head300pilot also fails: sequence error77.37%→
87.26%as emitted phones fall299→120of769references, despite CTC/frame loss halving.
Its120greedy emission peaks are82.5%correct at the original human frame centers;
that precision does not compensate for649deletions or zero received highlighting.
Keep it frozen. `phone_separate_sequence.py` tests one specific mechanism:
independent39sound projection initialized by copying the same own parent sound
rows. Dense CE and CTC then share the causal trunk but have separate output
gradients. The seeded blank, data, priors, loss coefficients, optimizer schedule,
normalization and state behavior stay fixed. Constructor allocation restores RNG.
Initial four losses match bit-for-bit; cached/future/gradient/export/runtime
contracts pass. `train_nus_phone_ctc_heads.py` deliberately preserves the original
shared trainer as a resumable comparison. Head sharing is a hypothesis, not an
established cause of deletion collapse, and no gain is presumed.

Direct event targets now use original human phone starts, quantized to the first
20ms center inside each phone.99.6%are represented; ambiguous/unresolvable events
mask event supervision while original dense labels/times stay unchanged. The new
onset head sees current own GRU hidden state and its causal difference. A300update
pilot improves clean onset AP.0396→.4889, but fixed posterior.5recall is5.58%.
Its categorical event decoder and untrained-onset control both stall at line1of42
on jam01despite915/1129expected events versus616supplied phones. The shared
no-onset branch discards ongoing phone identity; these failures stay archived.

`phone_onset_hmm.py` instead retains dense phone/silence likelihoods every frame.
With received onset probability r and singing-activity probability v, a phone
stays with v(1-r), advances directly with vr, or enters a gap with1-v. A gap
advances with vr and otherwise stays; the final gap is absorbing. The last phone
stays while singing remains active. Each outgoing row sums to one, and repeated
identical phones can advance without a CTC blank. Dense CE-weight/train-prior
correction and all existing display/recovery thresholds remain the same.
This is an observation-conditioned hybrid, not a calibrated generative model.

`replay_phone.py --onset-hmm learned|fixed` computes identical cached acoustic/
onset heads in both arms. Fixed uses the original train-duration HMM; learned
uses the normalized received transition probabilities. It snapshots raw dense
emissions, activity, onsets, clocks and sources. Five focused graph/stream/actual-
loader checks pass (18with neighboring modes), including independent path
enumeration and bit-equal fixed/learned input arrays. Actual highlighting remains
to be judged from frozen received replays; no quality improvement is presumed.

The actual300tracking-only comparison has bit-equal dense/activity/onset/time
arrays: learned coverage3.85%/precision4.66%, fixed4.38%/4.77%. Both fail despite
advancing beyond the categorical stall. The source onset fit reached1000under
the unchanged2000schedule: clean AP.5607, point.5precision72.61%/recall26.14%,
dense phone55.17%. Actual learned1000coverage4.95%/precision7.50%,40missed, versus
3.29%/3.83%fixed with identical raw acoustic/onset/time arrays. Both fail. An
earlier identical learned replay had24.95s startup/RTF1.250/P95queue81.82s and
0coverage; preserve it alongside the repeat (2.20s/RTF.116/P95queue0), without
asserting the unestablished slowdown cause.

`phone_onset_path_loss.py` prepares real-mixture human-word supervision through
the same normalized dynamic transition topology. Words become canonical phones;
full paths end at the last phone/final silence, with positions left latent.
Training emissions undo CE weights and normalize; runtime separately applies
its declared Bayes frame-prior correction. No latent times are saved as labels.
Empty-text gaps are dense silence mathematically; any training use must respect
coarse source boundaries and weak original-stem activity masks. Independent
runtime path equality, repeated-phone finite-difference gradients and gap output
semantics pass. `train_onset_mixtures.py` now tests that loss with two timed NUS
anchors and two real-mixture sections per update. NUS retains original dense,
voice and onset labels; mixtures add weak voice and dense sound-occupancy BCE.
Empty-text gaps supervise only original-stem-screened interior frames. Four
focused checks cover masked gap gradients, no invented onset negatives, finite
all-head text gradients and train→no_grad-validation JIT parity. Actual four-
example CPU preflight is finite. Its100update review reduces weak gap voice
false positives but worsens actual coverage (4.95→3.27%) and clean/overlaid local
phone occurrence matching. Hold it, preserving full optimizer/source snapshots.

`diagnose_onset_matching.py` crosses model versus oracle emissions and transitions
on human-phone queries.59accepted4s NUS dev crops track82.55%clean/51.19%with fixed
-5dB accompaniment; mixture100falls to79.92%/37.75%. With oracle emissions and
model transitions the noisy controls exceed99.4%. Both overlay runs have identical
input PCM/query/augmentation hashes. This is an oracle local diagnostic, with no
full-lyric/recovery/display/latency claim. A full206s clean recording additionally
shows substantial position errors despite77.98%exact occurrence accuracy. Keep
that long-context problem separate from the accompaniment effect.

`train_phone_onsets_profile.py` preserves the original trainer and changes only
the accompaniment profile to clean/0/-5/-10dB. Original-mode preflight losses,
gradient norm and crop records reproduce the frozen original bit-for-bit; hard
mode gradients are finite. Same own dense parent/fresh onset seed, human labels,
sampling, model and2000schedule; compare fixed1000review points. A stronger
synthetic overlay is not natural-mixture ground truth or a completed scaling study.

The matched1000control preserves initial tensors, all logged crops, final four
RNG states and optimizer groups. Broader received coverage/precision is mixed:
jam01 worsens; jam02/eval01improve; eval05coverage51.33→57.75%but precision73.65→
66.52%; fresh08coverage20.20→7.57%. No overall winner or deployment threshold.
All predefined confidence-filter results remain available in the five-song receipt.

`train_onset_scaling.py` prepares a20vs73data-size counter for the failed human-
word mixture stage, not another architecture. It retains full source-row guards,
original onset1000parent, NUS anchors/loss/schedule and fixed development set.
To keep NUS sampling identical, every arm consumes the original full-pool random
draw; a subset arm discards its value and draws uniformly from its allowed rows
using a separate RNG. No unselected audio/target enters training. All realized
draws are logged; equal updates do not imply equal target/prefix exposure. First
verify full73mode preflight parity. No scaling outcome exists yet.
