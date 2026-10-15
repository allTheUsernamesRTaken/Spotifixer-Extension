"""Run STARS bilingual through the upstream inference pipeline, without reference durations."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import sys
from time import perf_counter

from align import configure_ffmpeg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--lyrics", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--coarse-alignment", type=Path,
                        help="Optional model-predicted lines to create three-line refinement chunks")
    args = parser.parse_args()
    args.audio, args.lyrics, args.output_dir = args.audio.resolve(), args.lyrics.resolve(), args.output_dir.resolve()
    root = Path(__file__).resolve().parent
    vendor = root / ".tools/vendor/stars"
    configure_ffmpeg()
    dictionary = {}
    for row in (vendor / "mfa_dict/english_mfa.dict").read_text(encoding="utf-8").splitlines():
        parts = row.split()
        if parts:
            dictionary[parts[0].lower()] = [phone for phone in parts[1:] if not phone.replace(".", "", 1).isdigit()]
    lines = [line.strip() for line in args.lyrics.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    groups = [re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)*", line) for line in lines]
    words = [word for group in groups for word in group]
    fallbacks = {}
    missing = set(word.lower() for word in words) - set(dictionary)
    if missing:
        from g2p_en import G2p
        pronounce = G2p()
        for word in sorted(missing):
            dictionary[word] = [phone for phone in pronounce(word) if phone.strip()]
            fallbacks[word] = dictionary[word]
    phone_set = set(json.loads((vendor / "chinese_and_english_phone_set.json").read_text()))
    phonemes, mapping = [], []
    for index, word in enumerate(words):
        pronunciation = dictionary[word.lower()]
        if set(pronunciation) - phone_set:
            parser.error(f"Unsupported pronunciation: {word} {pronunciation}")
        phonemes.extend(pronunciation)
        mapping.extend([index] * len(pronunciation))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = [{"item_name": "song", "wav_fn": str(args.audio), "word": words, "ph": phonemes, "ph2words": mapping}]
    offsets = {"song": 0.0}
    bounds = {"song": float("inf")}
    if args.coarse_alignment:
        import soundfile as sf
        coarse = json.loads(args.coarse_alignment.read_text(encoding="utf-8"))["segments"]
        if len(coarse) != len(lines) or any(re.sub(r"\W+", "", item["text"].lower()) != re.sub(r"\W+", "", line.lower())
                                           for item, line in zip(coarse, lines)):
            parser.error("Coarse model output must preserve all lyric lines")
        waveform, sr = sf.read(args.audio)
        metadata, offsets, bounds = [], {}, {}
        folder = args.output_dir / "chunks"
        folder.mkdir(exist_ok=True)
        for first in range(0, len(lines), 3):
            last = min(first + 3, len(lines))
            left_time = coarse[first]["start"] - 1.5 if first == 0 else (coarse[first - 1]["end"] + coarse[first]["start"]) / 2
            right_time = coarse[last - 1]["end"] + 1.5 if last == len(lines) else (coarse[last - 1]["end"] + coarse[last]["start"]) / 2
            left = max(0, int(left_time * sr))
            right = min(len(waveform), int(right_time * sr))
            if right <= left:
                parser.error("Invalid coarse chunk")
            name = f"chunk{first:03d}"
            path = folder / (name + ".wav")
            sf.write(path, waveform[left:right], sr, subtype="PCM_16")
            chunk_words = [word for group in groups[first:last] for word in group]
            chunk_phones, chunk_mapping = [], []
            for index, word in enumerate(chunk_words):
                chunk_phones.extend(dictionary[word.lower()])
                chunk_mapping.extend([index] * len(dictionary[word.lower()]))
            metadata.append({"item_name": name, "wav_fn": str(path), "word": chunk_words,
                             "ph": chunk_phones, "ph2words": chunk_mapping})
            offsets[name] = left / sr
            bounds[name] = (right - left) / sr
    meta_path = args.output_dir / "input_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    phone_dir = vendor / "data/processed/bilingual"
    phone_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(vendor / "chinese_and_english_phone_set.json", phone_dir / "phone_set.json")
    sys.path.insert(0, str(vendor))
    os.chdir(vendor)
    import torch
    import textgrid
    from stable_whisper import WhisperResult
    from inference.stars import AlignInfer
    from utils.commons.hparams import hparams

    sys.argv = ["stars.py", "--ckpt", "checkpoints/stars_bilingual/model_ckpt_steps_300000.ckpt",
                "--config", "configs/stars_bilingual.yaml", "--phset", "chinese_and_english_phone_set.json",
                "--metadata", str(meta_path), "-o", str(args.output_dir / "raw"),
                "--bsz", "1", "--max_tokens", "100000", "--ds_workers", "0", "--no_save_midi", "--sync_saving"]
    forward_times = []
    model_load_times = []
    original_build = AlignInfer.build_model

    def timed_build(self, *positional, **kwargs):
        torch.cuda.synchronize()
        started = perf_counter()
        model = original_build(self, *positional, **kwargs)
        torch.cuda.synchronize()
        model_load_times.append(perf_counter() - started)
        original_forward = model.forward

        def timed_forward(*positional, **kwargs):
            torch.cuda.synchronize()
            started = perf_counter()
            result = original_forward(*positional, **kwargs)
            torch.cuda.synchronize()
            forward_times.append(perf_counter() - started)
            return result

        model.forward = timed_forward
        return model

    AlignInfer.build_model = timed_build
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    AlignInfer(num_gpus=1).run()
    torch.cuda.synchronize()
    elapsed = perf_counter() - started
    max_padding = (hparams["frames_multiple"] + 1) * hparams["hop_size"] / hparams["audio_sample_rate"] + 0.001
    intervals = []
    clipped_words, max_clip_seconds = 0, 0.0
    for item in metadata:
        name = item["item_name"]
        tg = textgrid.TextGrid.fromFile(str(args.output_dir / f"raw/textgrid/{name}.TextGrid"))
        tier = next(tier for tier in tg if tier.name == "words")
        for interval in tier:
            if interval.mark and interval.mark != "<SP>":
                # Upstream pads mel frames to a network multiple. Trim only
                # that frame-rounding spill beyond the actual crop duration.
                spill = max(0.0, interval.maxTime - bounds[name])
                if spill > max_padding:
                    parser.error(f"STARS exceeded crop duration by {spill:.3f}s")
                clipped_words += spill > 0
                max_clip_seconds = max(max_clip_seconds, spill)
                intervals.append({"word": interval.mark, "start": min(interval.minTime, bounds[name]) + offsets[name],
                                  "end": min(interval.maxTime, bounds[name]) + offsets[name]})
    if [item["word"].lower() for item in intervals] != [word.lower() for word in words]:
        parser.error("STARS omitted or reordered words; cannot score complete lyrics.")
    segments, index = [], 0
    for line, group in zip(lines, groups):
        timings = [{"word": word, "start": float(intervals[index + offset]["start"]),
                    "end": float(intervals[index + offset]["end"])} for offset, word in enumerate(group)]
        segments.append({"text": line, "start": timings[0]["start"], "end": timings[-1]["end"], "words": timings})
        index += len(group)
    result = WhisperResult({"segments": segments}, force_order=False, check_sorted=True)
    result.save_as_json(str(args.output_dir / "alignment.json"))
    result.to_srt_vtt(str(args.output_dir / "alignment.srt"), word_level=False)
    summary = {
        "model": "STARS chinese_english_bilingual 300000 steps", "device": "cuda",
        "pipeline_seconds": round(elapsed, 3),
        "main_model_load_seconds": round(sum(model_load_times), 3),
        "main_forward_seconds": round(sum(forward_times), 3),
        "runtime_definition": "pipeline includes model/pitch loading, preprocessing, all annotation heads and TextGrid output; forward includes main network and decoding",
        "peak_cuda_allocated_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
        "segments": len(segments), "g2p_fallbacks": fallbacks,
        "coarse_refinement": bool(args.coarse_alignment), "chunk_count": len(metadata),
        "frame_padding_clipped_words": clipped_words,
        "maximum_frame_padding_clip_ms": round(max_clip_seconds * 1000, 3),
        "maximum_allowed_frame_padding_ms": round(max_padding * 1000, 3),
        "chunking": "three consecutive lyric lines, disjoint midpoint cuts from raw-mix Whisper base.en; outer edges padded 1.5 s" if args.coarse_alignment else "whole recording",
        "pitch": "upstream default Parselmouth; RMVPE initialized but use_rmvpe is false in published config",
    }
    (args.output_dir / "run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
