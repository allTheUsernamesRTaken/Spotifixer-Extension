"""Run the published English SOFA v0.0.5 checkpoint on supplied lyrics."""

import argparse
import json
from pathlib import Path
import re
import sys
from time import perf_counter

from align import configure_ffmpeg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--lyrics", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--coarse-alignment", type=Path,
                        help="Optional model-predicted line timings to create short refinement chunks")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    configure_ffmpeg()
    sys.path.insert(0, str(root / ".tools/vendor/sofa"))
    import torch
    from modules.g2p.dictionary_g2p import DictionaryG2P
    from modules.task.forced_alignment import LitForcedAlignmentTask
    from stable_whisper import WhisperResult

    lines = [line.strip() for line in args.lyrics.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    groups = [re.findall(r"[A-Za-z]+(?:['\u2019][A-Za-z]+)*", line) for line in lines]
    words = [word.replace("\u2019", "'").lower() for group in groups for word in group]
    g2p = DictionaryG2P(dictionary=str(root / ".models/sofa/tgm_sofa_dict.txt"))
    missing = sorted(set(words) - set(g2p.dictionary))
    fallbacks = {}
    if missing:
        from g2p_en import G2p
        pronounce = G2p()
        for word in missing:
            phones = [re.sub(r"\d", "", phone).lower() for phone in pronounce(word) if phone.strip()]
            g2p.dictionary[word] = phones
            fallbacks[word] = phones
    args.output_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(args.audio.resolve(), words, 0.0)]
    chunks = []
    if args.coarse_alignment:
        import soundfile as sf
        coarse = json.loads(args.coarse_alignment.read_text(encoding="utf-8"))["segments"]
        if len(coarse) != len(lines) or any(re.sub(r"\W+", "", item["text"].lower()) != re.sub(r"\W+", "", line.lower())
                                           for item, line in zip(coarse, lines)):
            parser.error("Coarse model output must preserve all lyric lines")
        waveform, sr = sf.read(args.audio)
        jobs = []
        for first in range(0, len(lines), 3):
            last = min(first + 3, len(lines))
            # Disjoint groups prevent neighboring chunks assigning different
            # lyric words to the same audio. Only coarse model outputs are used.
            left = coarse[first]["start"] - 1.5 if first == 0 else (coarse[first - 1]["end"] + coarse[first]["start"]) / 2
            right = coarse[last - 1]["end"] + 1.5 if last == len(lines) else (coarse[last - 1]["end"] + coarse[last]["start"]) / 2
            start_frame = max(0, int(left * sr))
            end_frame = min(len(waveform), int(right * sr))
            if end_frame <= start_frame:
                parser.error("Invalid coarse chunk")
            folder = args.output_dir / "chunks"
            folder.mkdir(exist_ok=True)
            path = folder / f"{first:03d}.wav"
            sf.write(path, waveform[start_frame:end_frame], sr, subtype="PCM_16")
            chunk_words = [word.replace("\u2019", "'").lower() for group in groups[first:last] for word in group]
            jobs.append((path.resolve(), chunk_words, start_frame / sr))
            chunks.append({"first_line": first, "last_line_exclusive": last,
                           "start": start_frame / sr, "end": end_frame / sr})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    started = perf_counter()
    model = LitForcedAlignmentTask.load_from_checkpoint(
        str(root / ".models/sofa/tgm_sofa_v005.ckpt"), map_location="cpu", weights_only=True,
    ).to(device).eval()
    model.set_inference_mode("force")
    model.on_predict_start()
    if device == "cuda":
        torch.cuda.synchronize()
    loaded = perf_counter()
    import numpy as np
    all_phones, all_phone_intervals, all_words, all_intervals, confidences = [], [], [], [], []
    with torch.inference_mode():
        for path, chunk_words, offset in jobs:
            ph_seq, word_seq, mapping = g2p(" ".join(chunk_words))
            if word_seq != chunk_words:
                parser.error("Phonemizer changed the supplied words")
            prediction = model.predict_step((path, ph_seq, word_seq, mapping), 0)
            _, duration, confidence, phones, phone_intervals, predicted_words, intervals = prediction
            all_phones.extend(phones)
            all_phone_intervals.extend(np.asarray(phone_intervals) + offset)
            all_words.extend(predicted_words)
            all_intervals.extend(np.asarray(intervals) + offset)
            confidences.append(float(confidence))
    if device == "cuda":
        torch.cuda.synchronize()
    finished = perf_counter()
    if all_words != words:
        parser.error("SOFA omitted or reordered supplied words; cannot score complete lyrics.")
    intervals = np.asarray(all_intervals)
    segments, index = [], 0
    for line, group in zip(lines, groups):
        timings = [{"word": word, "start": float(intervals[index + offset][0]),
                    "end": float(intervals[index + offset][1])} for offset, word in enumerate(group)]
        segments.append({"text": line, "start": timings[0]["start"], "end": timings[-1]["end"], "words": timings})
        index += len(group)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = WhisperResult({"segments": segments}, force_order=False, check_sorted=True)
    result.save_as_json(str(args.output_dir / "alignment.json"))
    result.to_srt_vtt(str(args.output_dir / "alignment.srt"), word_level=False)
    summary = {
        "model": "tgm_sofa_v005", "backend": "SOFA English, direct upstream predict_step",
        "device": device, "torch_version": torch.__version__,
        "model_load_seconds": round(loaded - started, 3),
        "alignment_seconds": round(finished - loaded, 3), "segments": len(segments),
        "confidence": sum(confidences) / len(confidences),
        "coarse_refinement": bool(args.coarse_alignment), "chunk_count": len(jobs),
        "chunking": "three consecutive lyric lines, disjoint midpoint cuts from raw-mix Whisper base.en; outer edges padded 1.5 s" if chunks else "whole recording",
        "postprocessing": "upstream raw prediction; no optional AP detector or exporter adjustments",
        "g2p_fallbacks": fallbacks,
    }
    (args.output_dir / "run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.output_dir / "phones.json").write_text(json.dumps({"phones": all_phones, "intervals": np.asarray(all_phone_intervals).tolist()}, indent=2), encoding="utf-8")
    if chunks:
        (args.output_dir / "chunks.json").write_text(json.dumps(chunks, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
