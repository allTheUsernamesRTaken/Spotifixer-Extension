# Human timed-lyric sources inspected October 16, 2026

Decision: reconsider MulJam as primary supervision. The owner's three listening
checks found an added word and non-English audio labeled English. Preserve that
pilot and all smoke states; do not run a large fit on its unverified labels.
Prioritize independently authored/corrected annotations. A model may help find
errors or recording matches, but its outputs must not silently become truth.

| Source | Verified facts | Fit for this project |
| --- | --- | --- |
| [Archived UltraStar collection](https://github.com/razzertronic/usdx-songs) | Downloaded pinned `e278c5851844b88734eaab0dcb34a3218a77e5f1`, latest commit April 16, 2021. 748 chart files;465 explicitly `English`,281 raw English artist strings.21 additional charts say `Englisch`, not included in465. Note text, start beats, durations, BPM and GAP are supplied. | Largest concrete candidate pool found. Community karaoke provenance, independent of Whisper/GPT/MulJam. **Not proof that every chart is manually authored or accurately timed.**405/465 English files lack a creator tag; none has an explicit YouTube ID. Exact recording pairing is unresolved. |
| [derco0n UltraStar collection](https://github.com/derco0n/UltrastarSongs) | Downloaded pinned `528f05b60cc8d6bc84b818adf7b6890db713ef68` text archive.29 info files,12 with YouTube URLs, including unfinished staging examples. [Contribution guide](https://github.com/derco0n/UltrastarSongs/blob/master/contributing.md) describes manual tapping/layout and note correction. | Three finished English charts downloaded with their exact supplied YouTube recordings: Bloodbound–Moria (Live), Brothers of Metal–Yggdrasil, Powerwolf–Demons are a girls best friend. All credited LDD. Original notes/BPM/GAP preserved; no acoustic model generated or adjusted labels. Manual spot-check pending; this small metal-heavy sample does not establish broader corpus reliability. |
| [DALI](https://github.com/gabolsgabs/DALI) | [Original paper](https://arxiv.org/abs/1906.10606):5358 tracks originate in human karaoke lyric/note annotations. Audio selection, offset and tempo adjustment use automatic singing-voice matching. Repo's105-song v1 ground truth manually checks offset/fr parameters. | Human-origin lyrics, not hallucinated ASR text. Still **hybrid timing**, not every word hand corrected. Distinguish raw annotations, automatic correction and human global verification; actual audio availability/access not yet verified. |
| [MUSDB18 word-level extension](https://zenodo.org/records/15547046) |45 English songs. A professional producer manually adjusted every word timestamp and corrected text, using a model alignment as an initial draft; approximately80 hours of annotation work. | Strongest explicit per-word human-verification statement found. Small but valuable independently corrected reference. Keep artists held out if used for evaluation; no labels/audio acquired yet. |
| [MUSDB18 lyrics extension](https://zenodo.org/records/3989267) |141 English songs:96 train/45 test. Segment text and start/end annotations include single/multiple singers and no-singing labels. | Useful complementary supplied-text/segment supervision, not equivalent to the45-song manually corrected word-level release. Exact annotation method/recording acquisition still to inspect. |
| [YouTube captions](https://developers.google.com/youtube/v3/docs/captions) | YouTube distinguishes ASR tracks and whether timing was automatically synchronized. Uploaded timecodes are used when `isAutoSynced=false`. | Curate uploader-timed, original-language tracks; exclude ASR, auto-sync and translations. An uploaded non-ASR track can itself originate from external AI, so metadata alone is not proof of manual authorship. [Official caption download API](https://developers.google.com/youtube/v3/docs/captions/download) requires edit permission; do not assume arbitrary public captions are downloadable through it. |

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

## Data size and scaling: planning estimates, not project results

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
