# Spotifixer project context

## Current work period and archived research

The new work period starts from committed checkpoint `2d7b623` in a new chat.
The previous chat must remain paused. Native Goals belong to their own chats;
do not transfer or resume the previous chat's Goal.

The owner's new work-period direction authorizes implementation now and
supersedes conflicting older restrictions. Training a custom streaming model is
the primary investigation. Latest owner steering makes **training from scratch
the primary model path**, to gain experience beyond prior YOLO fine-tuning. All
learned acoustic weights on that path receive fresh initialization; ordinary
constant scales/biases and documented training-derived priors are appropriate.
Do not silently use a pretrained encoder/features and call it scratch training.
Existing architectures, fixed signal processing and standard libraries are fine.
Keep a fine-tuned pretrained comparison baseline on comparable data and measured
streaming conditions; neither initialization must win. Separate architecture,
normalization/state changes and initialization effects in conclusions.
The archived scratch phone candidate uses cached CNN/GRU state and per-frame
normalization; preserve its original recomputed-window baseline and runtime
evidence. Candidate state and decisions live in PROJECT_STATUS.md rather than
being mandated by this file. New architectures/objectives must earn further
work through held-out discrimination and actual highlighting, not lower loss.
The extension now has an opt-in experimental first-listen path alongside the
completed-recording cache. Controlled tab-capture plumbing is verified; current
models have not established useful highlighting quality. Do not equate those.
CNN-only pretrained initialization is a narrow comparison, not a substitute for
evaluating the value of a full pretrained encoder. Neither is presumed better.
The prior poor wav2vec2/MMS/singing-CTC, Whisper, NUS and SOFA results are relevant
baselines, not evidence that pretraining is untested or that scratch must succeed.

The owner closed the previous SOFA experiments on 2026-10-16. Preserve their
evidence and archived states. Existing models may be reused as teachers,
baselines or components when justified; the blanket closure of borrowed models
is superseded. Do not resume an indefinite series of small SOFA variations or
execute future-work commands from historical checkpoints as current authority.

Preserve the work-period deadline: **Saturday October 17, 2026, 22:00
America/Toronto = 2026-10-18T02:00:00Z, epoch 1792288800**. At that time preserve
a resumable checkpoint; an unfinished feature is not complete.

## Broad goal

Build useful automatic lyric syncing for songs whose lyrics have no timestamps
in the Spotify web player. Spotifixer already fetches missing lyrics from
lyrics.com. Extend it so listeners can follow the current sung line, including
obscure songs. Start with English and the existing Chrome/Edge extension.

Prioritize substantial, defensible ML/SWE resume value and a working feature:
measured tradeoffs, maintainable code and reproducible evidence. A larger
training effort, additional appropriate data and reasonably priced cloud compute
are acceptable when justified. Expected use is personal/small scale, roughly
300 users, so ongoing cost matters.

## Data/model pilot

Start with roughly 200 training songs rather than collecting thousands. Inspect
the strongest existing baseline and reusable evaluation, teacher, capture and
extension infrastructure. Build and manually audit a small data pipeline for
exact recording matches, lyric correctness, timing offsets, sung-line starts,
singing ends and instrumental gaps. Teacher agreement alone is not proof of
accurate labels. Choose public datasets/assets by recording identity,
supervision quality and access/usage terms. Keep separate development and
untouched artist-held-out test sets. Previously inspected songs are regression
data, never an untouched test set.

Latest owner steering: prioritize human-authored or manually corrected timed
lyrics over unverified model-generated supervision. Reconsider MulJam as the
primary training source after the owner's listening audit found wrong words and
a non-English recording labeled English. Investigate archived community karaoke
charts, DALI's actual human/automatic provenance, human-verified research corpora
and uploader-timed captions. Ordinary YouTube acquisition is permitted within the
existing no-DRM/no-paid-run/no-upload boundaries. Open-source-only data is not a
requirement for this private project; still record source access/usage terms.
Do not label an entire repository or any non-ASR caption track human-authored
without provenance, or call global timing checks word-by-word manual validation.

Exact co-packaged studio vocal stems may support declared training augmentation
and weak activity targets. They are original recordings, distinct from model
teachers. Preserve source hashes/sample clocks and a full-mixture control;
actual first-listen evaluation receives mixtures. Clean-vocal diagnostics are
oracle inputs and must be labeled separately. Repeated vocalization-only source
sections can be acoustically ambiguous even when correctly transcribed; do not
interpret coarse section identity scores as exact sung-line highlighting gold.

NUS-48E is a separate small phonetic supplement: public author-linked sung audio
with manually annotated phone intervals. Spoken annotations are automatic and
excluded. Preserve original times; flag overlaps, mask ambiguous/unknown frames,
and quarantine the ADIZ-09 recording with a large timing-offset candidate. Its
36 training / 11 accepted development recordings have disjoint singers but
overlapping compositions; they are not independent song counts or final test
data. Keep direct frame classification, CTC sequence loss and supplied-lyric
tracking distinct: the dense phone model's output0 means annotated silence,
not CTC blank. All learned acoustic weights on this route also start fresh.
Later stages may continue these own scratch-trained weights; record the lineage
and do not describe continuation as fresh initialization. The archived real-mix
stage retains dense frame CE and adds canonical-phone CTC from human-author
words, with a separate learned sequence blank. Canonical pronunciations are
linguistic conversion, not human phone-time annotations. Preserve original
checkpoints/source when repairing resume contracts; verify optimizer/RNG parity.
The new direct human-phone CTC investigation instead uses original NUS sung-phone
interval sequences, retaining adjacent repeated sounds and excluding ambiguous
sequence crops while keeping valid dense-frame supervision. It continues the own
scratch-trained overlay parent; no external acoustic weights or canonical-word
targets enter this stage. Source-target checks are not new listening certification.
Both shared/independent-head300 CTC pilots lose phone recall despite lower loss;
their matched control does not establish a head-sharing cure. Preserve both.
Direct phone-onset labels now derive from the first original20ms center inside
each human phone interval, masking ambiguous/unrepresentable events. Original
times remain unchanged; these are derived event labels, not human CTC blanks.
The onset model continues own scratch weights and adds a fresh causal onset head.
Its initial categorical event tracker stalls despite improved boundary ranking.
Preserve that evidence; investigate dense acoustic matching with learned onset
transition guidance, and keep model, tracker, initialization and data effects
distinct. No loss/target-representation result proves useful highlighting.
The onset1000checkpoint improves clean boundary ranking but still fails useful
received highlighting. The current bounded real-mixture continuation retains
original NUS dense/onset anchors and learns complete latent canonical-phone paths
from human-author words. Original studio activity is a weak target; empty gaps
supervise only screened interior frames, never coarse section edges. Preserve
the slow received replay as well as its measured repeat; identical inputs do not
guarantee identical startup/backlog. Do not infer model quality from loss alone.
The real-mixture onset-path100pilot is held after degraded phone matching despite
fewer gap false positives. Crossed oracle diagnostics distinguish acoustic from
transition errors: oracle phone queries/times are diagnostic inputs, never actual
first-listen quality. The evaluated augmentation control keeps original
own dense3250parent/fresh onset initialization, labels/crops/RNG/model/loss and
schedule; only accompaniment strengths change to clean/0/-5/-10dB. Preserve the
original clean/+5/0/-5fit. Its matched1000five-song review is mixed, not an overall
win. Training/profile changes do not constitute the still-unfinished data-size
study. A bounded20vs73counter must preserve the NUS anchor/noise trajectory while
changing only real-mixture pool membership; unused full-pool metadata draws for
RNG coupling are not training examples. Record actual exposure and repetitions.
CSD source pairs have passed limited physical/source checks as a possible
supplement, without new listening certification. Its human
note/syllable times and phonetic sequences are not individual phone intervals;
one singer/two keys must not be counted as independent artist/song diversity.

The phone/onset investigations above are historical evidence and preservation
contracts, not instructions to continue their variants. The completed five-song
reviews show isolated precision/coverage gains but no dependable replacement for
the older NUS baseline. The short20vs73counter does not justify scaling that
objective or establish a scaling law. Do not resume dwell/coefficient/confidence/
augmentation sweeps without a new diagnosis that changes the decision.

Implement a concrete streaming design: explain received-audio matching to
supplied lyrics, silence/repeated sections, lost-position recovery and seeking.
Train a useful baseline and compare pretrained versus scratch initialization
under comparable conditions. Separate data, acoustic-model and tracker effects;
use a data-scaling experiment to decide whether more collection is worthwhile.
Evaluate actual first-listen highlighting against the strongest baseline at
comparable display precision and measured latency, including compute/backlog,
abstention, missed lines, drift and recovery. Lower training loss or better
offline alignment alone is not success. Repair labels or change model/tracker
when diagnosis supports it; scale only when evidence supports it.

## Ownership during an active autonomous build

Own the broad outcome. Research, implement, test, inspect failures, revise the
approach and continue. A completed benchmark/report or a failed model is an
intermediate result, not a reason to request "continue," offer the obvious next
action, or prepare another launch prompt.

Choose models, algorithms, experiments and architecture yourself. You may install
project-local dependencies, obtain appropriate public data, run bounded local
fine-tuning when justified, optimize inference, and integrate the local service
and extension. Revise earlier plans based on evidence. CTC is a candidate, not a
mandate. Do not stop at the first negative baseline or repeat uninformative work.

Make routine reversible decisions without permission. Ask only for information
or an action actually needed from the user, new spending/publication, or a
consequential tradeoff the context cannot resolve. Continue independent work
while waiting. Browser sign-in/permissions may require the user; controlled
playback and saved recordings allow most work to proceed.

Optimize useful experimental decisions and verified progress per unit of model
usage. Automate repetitive scoring, extraction, monitoring, comparisons and
report assembly with simple reusable scripts. Prefer targeted reads and compact
summaries; do not build another orchestration framework. Before a substantive
experiment state the uncertainty, the decision its outcomes change and its
stopping point. Interpret existing results before adding variants. Periodically
reassess the overall approach against the strongest baseline and actual received
highlighting; change direction when warranted, including reconsidering whether
the current family has received too much attention.

Match rigor to the claim: preserve provenance, leakage checks, streaming causality,
honest evaluation and reproducibility. Reserve exact RNG parity and elaborate
controls for claims or repairs that need them. A few lower-cost subagents are
authorized for bounded routine tasks when savings exceed coordination overhead.
The Sol supervisor retains architecture, loss/label semantics, experimental
decisions and interpretation. Assign disjoint edits or read-only work; retain
one heavy GPU job. This supersedes the earlier one-agent restriction for these
delegations, without authorizing unrelated chats or changes to the previous chat.

## Product and evidence

The tested Spotify capture path supplies rendered audio received so far, not the
full/future song. Hosting does not change this. Keep first-listen predictions,
intentional playback delay, and cached timestamps after a completed recording
distinct. Investigate their tradeoffs without silently substituting an offline
demo for first-listen syncing. Do not bypass DRM or extract encrypted streams.

Held-out reference annotations are for evaluation only. Training annotations may
supervise training songs; never fit or select on untouched test references.
Measure predictions when actually available, including compute/backlog,
abstention and missed lines. Label offline,
oracle, synthetic, replay and live-browser results accurately. Previously
inspected recordings are development/regression data for future iterations.

The desired outcome is a reproducible, tested local feature with measured
quality, latency, failures and compute cost. Exercise capture through prediction
and highlighting, track changes, pause/seek, recovery and low-confidence fallback.
Establish defensible acceptance criteria; the old 85% coverage/<2 s targets are
provisional. Do not weaken scoring to declare success. Prepare economical
deployment when warranted; actual public rollout can await final approval.

## Continuity and resources

Read [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md) for current evidence and
pointers. Preserve dirty/untracked work and frozen benchmark receipts. Keep audio,
weights and large outputs ignored. Reuse the local Python/GPU setup first; isolate
incompatible dependencies. Use one heavy GPU job at a time; bounded lower-cost
delegation follows the ownership rules above. The old
5 GiB download and 15 GiB output caps are removed. Inspect storage and estimate
requirements before acquisition; preserve existing assets and leave operating
headroom.

Cloud is available, but before the first paid run prepare a concrete run plan,
estimated maximum charge and proposed total spending ceiling for owner approval.
Continue useful local work while waiting. No paid run, purchases, public rollout,
pushes, account changes or external uploads without authorization.

Keep a compact checkpoint in PROJECT_STATUS.md: evidence, decisions, next action,
owned jobs/commands, outputs and the current work-period deadline. Reuse simple
resumable batches; do not build another orchestration framework. Historical
docs/overnight/STATE.json marks the first benchmark complete, not this feature.

Continue an active build until the feature is verified, its work budget ends,
or meaningful progress truly requires external input. Budget exhaustion leaves
an unfinished objective, not success. Follow native Goal lifecycle rules.
Instructions preserve context but do not themselves start a Goal, schedule work
or restart after usage resets. Scoped user requests and explicit stops take
precedence; this file does not turn every repository question into a build.
