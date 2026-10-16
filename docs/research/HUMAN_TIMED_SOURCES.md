# Human timed-lyric sources inspected October 16, 2026

Decision: reconsider MulJam as primary supervision. The owner's three listening
checks found an added word and non-English audio labeled English. Preserve that
pilot and all smoke states; do not run a large fit on its unverified labels.
Prioritize independently authored/corrected annotations. A model may help find
errors or recording matches, but its outputs must not silently become truth.

| Source | Verified facts | Fit for this project |
| --- | --- | --- |
| [Archived UltraStar collection](https://github.com/razzertronic/usdx-songs) | Downloaded pinned `e278c5851844b88734eaab0dcb34a3218a77e5f1`, latest commit April 16, 2021. 748 chart files;465 explicitly `English`,281 raw English artist strings.21 additional charts say `Englisch`, not included in465. Note text, start beats, durations, BPM and GAP are supplied. | Largest concrete candidate pool found. Community karaoke provenance, independent of Whisper/GPT/MulJam. **Not proof that every chart is manually authored or accurately timed.**405/465 English files lack a creator tag; none has an explicit YouTube ID. Exact recording pairing is unresolved. |
| [derco0n UltraStar collection](https://github.com/derco0n/UltrastarSongs) | Downloaded pinned `528f05b60cc8d6bc84b818adf7b6890db713ef68` text archive.29 info files,12 with YouTube URLs, including unfinished staging examples. [Contribution guide](https://github.com/derco0n/UltrastarSongs/blob/master/contributing.md) describes manual tapping/layout and note correction. | Stronger source-pair provenance for a small first acquisition test. Exclude staging, check English and original/live editions. Bloodbound–Moria has creator LDD, Live edition, GAP29211ms and an explicit source video. It is not yet downloaded/audited. |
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
starts and durations. Preserve line breaks, melismas and supplied sung ends;
do not invent ends at the next line start. Handle or reject legacy relative
timing, tempo changes, negative beats and multiple voices explicitly.

Current acquisition:2,287,331 bytes largest text archive +160,870 bytes linked
collection. Metadata/raw texts stay ignored at
`experiments/streaming-pilot/results/{ultrastar-inventory-v1,human-source-inventory-v1}`.
No200-song human corpus or exact-recording mapping is claimed ready. Open-source
licensing is not a project requirement; source access/usage terms still belong
in provenance. No external upload, paid compute or public release occurred.

Next implementation: choose a small finished English chart subset with explicit
source recordings; parse supplied timings and verify recording editions/endpoints
before rebuilding the roughly200-song training pilot. Use word-verified human
material for independent evaluation, not unchecked pseudo-label agreement.
