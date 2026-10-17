# Human timed-lyric sources inspected October 16, 2026

Decision: reconsider MulJam as primary supervision. The owner's three listening
checks found an added word and non-English audio labeled English. Preserve that
pilot and all smoke states; do not run a large fit on its unverified labels.
Prioritize independently authored/corrected annotations. A model may help find
errors or recording matches, but its outputs must not silently become truth.

Oct17 08:04Z access follow-up: the official [DALI v1 record](https://zenodo.org/records/2577915)
also currently marks its files restricted and requires an access request. The
author's [versions page](https://github.com/gabolsgabs/DALI/blob/master/versions/README.md)
links that record for v1; its public code/metadata and105global offset/tempo
checks are not the full unrestricted training annotations. No payload acquired
or additional request/account action made. V1 is not an immediate access fallback
while the owner's v2request is pending.

Oct17 08:40Z additional source check: [PopBuTFy](https://github.com/MoonInTheRiver/NeuralSVB)
publishes English audio/text-label links, but its [application terms](https://github.com/MoonInTheRiver/NeuralSVB/blob/master/resources/apply_form.md)
require an identified official-email application and include indemnity/employer
representation. No application, acceptance or payload acquisition. [CSD](https://github.com/equal-singer/CSD)
has50English compositions in two keys from one singer, manually refined syllable
onsets/offsets but explicitly no phonetic alignment. It is a possible small
syllable supplement, not200independent songs or a replacement for diverse mixtures.

Oct17 10:56Z CSD format inspection: official public
[v1.1record](https://zenodo.org/records/4916302) has a1.851GBZIP; checked central
directory contains100English WAVs totaling1.474GB.183261ranged bytes suffice for
the index and three fixed-hash label examples. CSV has start/end/pitch/syllable;
paired text gives human phonetic sequences. Three source/prepared recording pairs
are being acquired for physical/source checks, not training. Preserve original
times and recordings; do not reinterpret syllable boundaries as phone starts.
The [separate refined-note release](https://github.com/seyong92/CSD_reannotation)
specifically defines vowel onset, excluding voiced-consonant onset, so it cannot
silently replace sung-word/phone-start gold. Remaining local storage supports a
small sample, not the whole source plus extracted/prepared audio.

| Source | Verified facts | Fit for this project |
| --- | --- | --- |
| [Archived UltraStar collection](https://github.com/razzertronic/usdx-songs) | Downloaded pinned `e278c5851844b88734eaab0dcb34a3218a77e5f1`, latest commit April 16, 2021. 748 chart files;465 explicitly `English`,281 raw English artist strings.21 additional charts say `Englisch`, not included in465. Note text, start beats, durations, BPM and GAP are supplied. | Largest concrete candidate pool found. Community karaoke provenance, independent of Whisper/GPT/MulJam. **Not proof that every chart is manually authored or accurately timed.**405/465 English files lack a creator tag; none has an explicit YouTube ID. Exact recording pairing is unresolved. |
| [derco0n UltraStar collection](https://github.com/derco0n/UltrastarSongs) | Downloaded pinned `528f05b60cc8d6bc84b818adf7b6890db713ef68` text archive.29 info files,12 with YouTube URLs, including unfinished staging examples. [Contribution guide](https://github.com/derco0n/UltrastarSongs/blob/master/contributing.md) describes manual tapping/layout and note correction. | Three finished English charts downloaded with their exact supplied YouTube recordings: Bloodbound–Moria (Live), Brothers of Metal–Yggdrasil, Powerwolf–Demons are a girls best friend. All credited LDD. Original notes/BPM/GAP preserved; no acoustic model generated or adjusted labels. Owner reports all three seem good after listening. Song-level positive spot checks, not whole-song certification; this small metal-heavy sample does not establish broader corpus reliability. |
| [DALI](https://github.com/gabolsgabs/DALI) | [v2 paper](https://reference-global.com/article/10.5334/tismir.30?tab=article), tables 2–3: 7756 songs, 5913 English, 2866 artists, 488.1 h music / 247.2 h vocals across all languages. v1 has 5358 songs / 4018 English. Human karaoke text/note times; models select recordings and adjust global offset/tempo. Repo's 105-song v1 ground truth checks offset/fr, not each word. | Preferred larger **training candidate subject to access, filtering and audit**. Paper §6.2 explicitly retains wrong note starts/ends, misspellings and omitted vocalises. Official [v2 files](https://zenodo.org/records/3576083) require access approval and specify free noncommercial research / CC BY-NC-SA 4.0. No access request sent and no DALI audio/labels acquired. Matched video availability has to be measured; published counts are not current downloadable counts. |
| [MUSDB18 word-level extension](https://zenodo.org/records/15547046) |45 English songs. A professional producer manually adjusted every word timestamp and corrected text, using a model alignment as an initial draft; approximately80 hours of annotation work. | Strongest explicit per-word human-verification statement found. Small but valuable independently corrected reference. Keep artists held out if used for evaluation; no labels/audio acquired yet. |
| [MUSDB18 lyrics extension](https://zenodo.org/records/3989267) |141 English songs:96 train/45 test. Segment text and start/end annotations include single/multiple singers and no-singing labels. | Useful complementary supplied-text/segment supervision, not equivalent to the45-song manually corrected word-level release. Exact annotation method/recording acquisition still to inspect. |
| [YouTube captions](https://developers.google.com/youtube/v3/docs/captions) | YouTube distinguishes ASR tracks and whether timing was automatically synchronized. Uploaded timecodes are used when `isAutoSynced=false`. | Curate uploader-timed, original-language tracks; exclude ASR, auto-sync and translations. An uploaded non-ASR track can itself originate from external AI, so metadata alone is not proof of manual authorship. [Official caption download API](https://developers.google.com/youtube/v3/docs/captions/download) requires edit permission; do not assume arbitrary public captions are downloadable through it. |
| [NUS-48E](https://smcnus.comp.nus.edu.sg/archive/pdf/2012-2013/2013_05-Pub-NUS-48E.pdf) (checked Oct17 02:06Z) |48 sung recordings,20 compositions,12 singers;115min singing and54min speech. Paper §III.B: three annotators manually label sung phones/times as actually pronounced, with cross-checking. **Spoken** phone boundaries instead use automatic GMM/HMM alignment; keep these provenances distinct. |Potential clean acoustic/phonetic supplement, not48 independent songs or a large polyphonic corpus. The [official lab](https://smcnus.comp.nus.edu.sg/) links a [Drive folder](https://drive.google.com/open?id=12pP9uUl0HTVANU3IPLnumTJiRjPtVUMx). Payload availability, orthographic lyric mapping and payload terms not inspected; no files acquired. |
| [NHSS](https://arxiv.org/html/2012.00337) (checked Oct17 02:06Z) |100 performances of20 compositions by10 singers; table7 has285.24min singing and136.12min speech. Initial automatic word boundaries receive listening/spectrogram correction, then two other annotators verify all100 recordings; insertion/deletion/substitution pairs are removed. This is human-corrected supervision, not unreviewed model labels. |Clean-voice supplement with manually corrected words/times. The [project](https://hltnus.github.io/NHSSDatabase/) and [license §4–5](https://hltnus.github.io/NHSSDatabase/uploads/NUSLicence.pdf) require identified user/signature returned before use, for internal noncommercial research. No license signed/sent, access request or data acquisition. Owner action would be needed if this source becomes necessary. |

These two supplementary sources have limited composition/singer diversity;
published performance counts must not be presented as unique-song counts. Check
overlap with baseline pretraining before considering either for evaluation.
The current paired studio-input experiment uses already acquired MUSDB sources;
neither supplementary corpus is silently added to that control.

Oct17 05:50Z NUS-48E follow-through: official author-linked Drive publicly serves
the original paired files. README explicitly permits research-only use with
paper citation. Prepared48sung performances (1.093GBoriginals+219MBPCM); spoken
files excluded. Source formats include24bit stereo and16bit mono; preserve
originals and explicit downmix/sample clock. Parse/flag/ignore ambiguous frame
centers without shifting human times. Source activity check onall48 and visual
four-recording waveform/phone-span audit found ADIZ-09 has a consistent2.88s
offset candidate; quarantine, do not automatically repair.47pass physical timing
triage, not phonetic/human-listening certification.9train/3dev singers fixed
before payloads; accepted36train/11dev recordings. Composer overlap remains.
Fresh acoustic phone CE training uses this **separate** supplement after the
MUSDB input-curriculum control completed without useful benefit.

[HSD](https://arxiv.org/html/2209.15640) explicitly avoids model initialization and
has two-person phrase calibration, but its68 songs are62 Chinese/six Japanese;
not an English-pilot replacement. Its note times are derived from notation and
phrase calibration, not every note independently corrected.

USDB browsing currently requires login. No account created or sign-in attempted.
[USDB's charting guide](https://github.com/bohning/usdb_syncer/wiki/11-steps-to-create-the-perfect-song!)
describes manual syllable charts and explicit audio/video source metadata; that
source information matters more than grabbing an arbitrary same-title upload.

The [UltraStar format](https://github.com/UltraStar-Deluxe/format) supplies note
starts and durations. Its clock is implicitly quadrupled: **15/BPM seconds per
tick**, plus GAP/1000 seconds. Preserve line breaks, melismas and supplied sung ends;
do not invent ends at the next line start. Handle or reject legacy relative
timing, tempo changes, negative beats and multiple voices explicitly.

Current acquisition:2,287,331 bytes largest text archive +160,870 bytes linked
collection +14,100,194 bytes source audio +27,875,326 bytes16kPCM. Metadata/raw texts stay ignored at
`experiments/streaming-pilot/results/{ultrastar-inventory-v1,human-source-inventory-v1}`.
No200-song human corpus or exact-recording mapping is claimed ready. Open-source
licensing is not a project requirement; source access/usage terms still belong
in provenance. No external upload, paid compute or public release occurred.

The linked archive contains no LICENSE/COPYING file; the first video's metadata
does not declare a license. Do not infer an open-content grant from public
availability. Current scope is the owner's authorized private local inspection;
retain source credits and determine applicable terms before distribution.

Local review: `http://127.0.0.1:8795/quick.html` (`results/human-review-v2`).
Three short word excerpts and an intro per song, one-click verdicts, optional
highlight offset, original chart/source links, persistent progress and export
`spotifixer-human-karaoke-review.json`. Nine excerpt seeks/highlight boundaries,
export source identity and persistence passed browser QA; these are not human
accuracy judgments. No full-song accuracy certification follows from spot checks.
Owner subsequently reported: "i checked all 3 they seem good". Preserved as a
separate song-level report in `docs/evidence/2026-10-16/human-chart-owner-spotcheck-v1.json`;
no fabricated per-clip verdicts or exact boundary corrections. Keep original
preparation receipts unchanged and these three songs exposed for regression.

## Data size and scaling: planning estimates, not project results

Current supplement (23:38Z): official UltraStar songs/songs-stream pinned to
`c9246c799050acec96a03183df4b85493d283d51` / `551567850d7e68bdd41dc4e098449c117c90944e`.
Eight packages; four exact English chart/audio pairs prepared, two rejected for
different referenced media names, Jonathan Coulton's two songs reserved before
opening chart bodies/licenses/audio. Licenses preserved per package, not inferred
from repository publicity. Tiny useful supplement, not a large corpus.

[MUSDB18 lyrics extension](https://zenodo.org/records/3989267) explicitly states
author transcription, possible word errors and3–12s section boundaries chosen
around pauses. They are not necessarily lyric lines or exact singing endpoints.
Use unambiguous a/b text for CTC, reject*ambiguity/c competing phonemes, and retain
explicit d no-singing sections. No acoustic teacher generates those transcripts.
The [official audio record](https://zenodo.org/records/1117372) currently serves
the4,684,228,845-byte archive publicly (HEAD200 and exact byte-range206 verified).
This differs from the older SigSep page's access-request note; no restriction
was bypassed. Educational/research-only terms and source-specific rights remain.
Full download completed and matched the published MD5. The45-song word-corrected test
extension is still reserved and not downloaded.

Six exact original mixtures/studio vocal tracks are prepared for listening via
CRC-checked public ZIP members:4train/2dev artists,161.4MB received. Candidate
inventory after removing normalized official-test artists:74train songs/50artists,
16dev songs/10artists. Official test payloads/lyrics remain unopened. Fixed
artist-name hashing defines development before reading training labels. Metadata
normalization handles feat/parenthesized aliases; unknown artist aliases remain
a limitation. Local source checks found no parse errors across90candidate files.
Original-vocal energy is an optional **weak activity proxy**, not model-generated
lyrics or human framewise singing truth. Mixtures alone enter acoustic inference.

Full preparation completed for90candidate songs (74train/16dev); source mixtures,
original vocals and annotations occupy4.608GB beyond the4.684GB archive. Training
has4.643h music/2.480h transcribed vocal sections. The owner reports all12sample
checks seemed good with0issues. Exact source hashes bind that positive sample
report to the expanded corpus; no whole-song or exact-boundary certification is
inferred. First substantial scratch fit is now running locally. The owner plans
to request DALI access; no grant/files are available here yet.

At 3–4 min/song, 200 songs means 10–13 h of whole music; 1000 means 50–67 h;
3000–5000 means 150–333 h. Usable sung time is less, and duplicates, alternate
encodes and repeated performances do not provide the diversity of new songs.
The repos above are candidate pools, **not 1000 verified English recording pairs**.

[Ou, Gu and Wang, ISMIR 2022](https://archives.ismir.net/ismir2022/paper/000107.pdf)
report 14.84% word error with 10 h labeled solo singing using a full speech-pretrained
wav2vec2 context encoder; their full DSing training set is 149.1 h of sung segments.
That supports a low-data transfer-learning pilot. It does not establish a minimum
for mixed-audio streaming highlighting: their evaluation uses offline segmented
inputs and, for mixtures, vocal separation. Current Spotifixer prototype only
initializes the CNN; it does not inherit that paper's full pretrained model.

Owner-facing estimate: 1000 clean, diverse songs is a credible scale for adapting
a strong pretrained representation. It might produce a useful feature; no
accuracy promise or defensible from-scratch sufficiency claim yet. A random-init
model can memorize clips while failing unseen artists. More songs help when
coverage/generalization is the limiting factor, with diminishing returns; wrong
recordings/labels, silence handling and repeated-section tracking need direct fixes.

Use nested 50/100/200 training songs first, held-out artists and a fixed tracker.
Compare pretrained versus scratch under matched conditions, track both training
exposure/compute and convergence, and log sung hours/voices/genres. Scale to 500/
1000 only after better development highlighting at comparable display precision,
actual latency and compute. Keep test artists untouched; previously listened-to
recordings are regression data. Separate label corrections, acoustic changes and
tracker changes so a data curve has a defensible interpretation. Rebuild the
roughly 200-song pilot on better supervision before the main fits.

## Current model direction after owner preference and benchmark review

Use audited DALI English pairs plus independently sourced community charts for
the roughly 200-song pilot, if access is granted. Reserve artist-disjoint human-
corrected references such as MUSDB18's word extension for independent evaluation;
check artist/recording overlap across datasets before any split. DALI's proposed
NCC-quality split is not itself proof of an artist-disjoint highlighting test.

Owner now prioritizes scratch training to gain experience beyond previous YOLO
fine-tuning. Start with the implemented 5.5M-parameter CNN/three-unidirectional-GRU
character-CTC/singing model with all learned weights random. Keep pretrained
comparisons secondary, allow either to win, and verify future-audio exclusion and
actual latency for every encoder. Existing checkpoints/infrastructure are useful
benchmarks; a bigger borrowed model is not automatically the next experiment.

Correction to the prior generic pretrained recommendation: full speech wav2vec2
`WAV2VEC2_ASR_BASE_960H`, MMS and `mikezzb/wav2vec2-base-singing` were already tested
by the earlier `online-ctc/backend.py` pipeline and failed live gates. A six-artist
NUS-weak-label fine-tune also failed, and a larger adaptation overfit. See
`docs/LOCAL_SYNC_RESULTS.md` §ML iterations. Full wav2vec2-base-960h is the exact
cached comparison candidate, not an untried or proven solution. The new pilot's
CNN-only initialization comparison is a different, narrower question.

In the ISMIR 2022 paper, DSingtest
word error was 12.99% with speech pretraining/fine-tuning versus 39.13% without
either, after convergence (table 3). These offline transcription results support
the investigation; they are not Spotifixer performance or a scratch impossibility.

Archived failures are directly relevant to this product, but do not isolate
pretrained versus random initialization with the new data/objective/tracker.
Whisper base.en reached16.86% first-listen coverage on8songs. NUS weighted forward
v10 reached53.10–80.93% on5regression songs, failing gates despite low compute.
Its much better completed-recording cache scores use future audio and are a
different product mode. Selected SOFA heads reached0–8.24% on5regression songs;
the final full SOFA adaptation was never quality-evaluated before closure.
Do not rank these unlike sets/configurations as a single acoustic leaderboard,
claim the final SOFA adaptation failed a test it never ran, or resume its track.

Resume-value judgment: prioritize a working feature with defensible data,
controlled initialization/data-size ablations, measured quality/latency/compute,
seek/repeat/silence recovery and extension integration. Scratch training is
valuable as the owner's chosen primary learning objective and when it teaches a
useful tradeoff; scratch success is not guaranteed by prior baseline failures.
Do not present planned experiments as completed.

Access evidence: direct v2 page fetch returned HTTP429 once; indexed official
record confirms restricted files/access form. GitHub versions README still says
v2 "Soon" despite the published v2 paper; don't treat that stale line as absence
of v2. No account action, access submission or attempt to bypass restrictions.

Oct17 06:53Z follow-up: DSing is not a larger manually corrected training
replacement. Its [original paper §2.3–2.4](https://www.isca-archive.org/interspeech_2019/dabike19_interspeech.pdf)
uses prompt/energy alignment for training; an audit of100segments found60%fully
correct,32%partially correct and8%failed. Human correction applies to the small
development/test sets (0.7/0.8h). The [author repository](https://github.com/groadabike/Kaldi-Dsing-task)
requires permission for source audio. No request, payload download or third-party
mirror acquisition. Its scaling evidence remains relevant research, but it does
not solve our requirement for checked human training labels or mixture identity.

Oct17 07:07Z GTSinger candidate inspection: [paper §3.3–3.4](https://arxiv.org/html/2409.13832v2)
describes MFA drafts corrected by listening/spectrogram, including words, phones
and unvoiced regions; an additional expert samples25%. This is human-corrected
provenance, not unverified model-generated phone labels. Table2 gives13.13h
English singing by only3singers, including repeated natural/technique versions.
Pinned official [dataset](https://huggingface.co/datasets/GTSinger/GTSinger/tree/4426c862beed558b7e1cb8a4dce7e8c0c83bb208)
filename inventory contains4827English singing WAVs,6.776GB, plus speech excluded
from that count.32/32/36casefold title folders by singer; two provisional train
singers give67title strings, the third dev singer32, with12shared title strings.
These are not verified unique compositions or independent-song counts. Missing
TextGrid partners for some WAVs require source-format inspection. No audio or
annotation bodies downloaded;5.58MB of filenames and public license/README only,
preserved in results/gtsinger-{source-check-v2,english-inventory-v1}.13.4GiB free
does not justify grabbing every language or speech recording. The source license
says CC BY-NC-SA and additionally includes indemnity/employer-authorization
wording. No agreement represented/signed on behalf of the owner or employer;
resolve before payload use if selected. Keep current mixture experiment primary.
