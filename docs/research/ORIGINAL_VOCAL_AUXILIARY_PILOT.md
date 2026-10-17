# Original-studio vocal supervision pilot

Recorded 2026-10-17 after the failed weak-section contrastive controls. Earlier
crossed oracle diagnostics also found acoustic degradation under accompaniment.
The uncertainty is whether dense, reliable original-audio targets can improve
mixture acoustics while retaining the manually supervised singing sounds. This
is a new target investigation, not another transition/confidence/coefficient
sweep or proof that a particular architecture is optimal.

Continue the own scratch onset1000 parent (inference SHA
85329a9de320605fbdf343a4d55da645d7f94979156d6e295e6fff198e652ebd).
All its learned acoustic weights originated in the project's scratch lineage;
this stage is continuation, not a fresh acoustic restart. Add only a fresh
81-channel linear spectral head. No external acoustic weights or teacher model.

Use the same frozen 73-song MUSDB training pool and 160-section development
sample as the earlier mixture pilot. Exact co-packaged original-vocals.wav files
and mixtures have source hashes and matching 16 kHz sample clocks. Fixed
Hann/FFT/mel/log-energy transforms of the original vocal waveform provide dense
targets. They are original recordings, not model-separated vocals or new human
phone-time labels. Canonical text fields remain unused metadata for this loss.

Each update retains two original NUS anchor examples (clean and one random
music overlay at +5/0/−5 dB), with unchanged dense CE, voice BCE and onset BCE.
Two actual mixture sections learn mean spectral L1 plus 0.1 screened weak voice
BCE. Remove the latent canonical-phone path and dense-silence anchor on those
mixtures. No tracker, threshold or streaming normalization changes. This changes
supervision and adds a training head; it is not a pure architecture comparison.

Inference receives mixtures only. A later export must explicitly drop the
auxiliary head and prove that all retained inference weights are unchanged from
the trained checkpoint. The head's predictions are not a separated-audio feature
claim. Current capture plumbing remains distinct from highlighting quality.

One local GPU run, planned 2,000 updates at 1e−4, warmup100/cosine, first review
at 500, at most 2,400 seconds per invocation. Preserve 5 GiB headroom and the
02:00Z work-period deadline. No paid compute or new acquisition.

Select checkpoints by lowest loss on the original 88 NUS dev crops with fixed
−5 dB artist-disjoint screened music, subject to retaining initial clean voiced
phone accuracy within one percentage point. Report onset AP, source vocal L1
on weak sung/gap subsets, raw-mixture spectral baseline, and both weak activity
false positives and misses. Synthetic noisy-phone metrics have disjoint singers
but overlapping compositions; they are diagnostic, not actual highlighting.

Continue past 500 only if the noisy voiced-phone accuracy improves by roughly
three percentage points and the clean retention gate holds. Reconstruction loss
alone cannot justify continuation. If this gate passes, complete the planned
budget and freeze the dev-selected checkpoint before five received highlighting
replays against the strongest baseline at comparable precision and measured
availability/backlog. If it fails, hold this stage rather than sweep coefficients.

Three tests pass: inference identity to the parent before training, arbitrary
packets, source/target frame clocks and future-prefix invariance. Different FFT
batch tiling introduces sub-micro-unit float differences, not a source-time shift.
The four-example CPU gradient preflight is finite (norm3.8427, 2.93 seconds).
All prior models, results and source snapshots remain preserved.

The 500-update review is complete (343.22 seconds, 85.81 MB peak allocated GPU
memory). Clean phone accuracy fell from55.17%to54.03%; noisy accuracy changed
from28.02%to28.24%. No reviewed checkpoint passed both gates. At200clean
retention held but noisy accuracy was27.10%. Source L1 fell to.59694, largely
from improved gaps; on weak sung positives it was.60758 versus the raw-mixture
baseline.57710. Reconstruction improved without useful acoustic improvement.
**Hold this stage; no continuation, coefficient sweep or highlighting replay is
earned.** This early gate is not a convergence claim or a verdict on separation
as a general method. `review_vocal_auxiliary.py` produces the frozen
[review receipt](../evidence/2026-10-17/vocal-auxiliary-review-v1.json).
