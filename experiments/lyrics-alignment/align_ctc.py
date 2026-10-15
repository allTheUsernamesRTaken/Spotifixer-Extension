"""English lyric alignment with TorchAudio Wav2Vec2 or MMS-FA CTC checkpoints."""

import argparse
import json
from pathlib import Path
import re
from time import perf_counter

from align import configure_ffmpeg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--lyrics", type=Path, required=True)
    parser.add_argument("--model", choices=("wav2vec2-base-960h", "mms-fa"), default="wav2vec2-base-960h")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--emission-chunk-seconds", type=int, default=0,
                        help="Optional context-overlapped acoustic chunks; 0 uses the whole waveform")
    args = parser.parse_args()
    for path in (args.audio, args.lyrics):
        if not path.is_file():
            parser.error(f"Local input file not found: {path}")
    lines = [line.strip() for line in args.lyrics.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not lines:
        parser.error("The lyrics file is empty.")
    line_words = [re.findall(r"[A-Za-z]+(?:['\u2019][A-Za-z]+)*", line) for line in lines]
    normalized_text = "\n".join(lines).replace("\u2019", "'")
    if any(not words for words in line_words) or any(char.isdigit() or ord(char) > 127 for char in normalized_text):
        parser.error("This baseline supports English letters and apostrophes; expand numbers before alignment.")

    ffmpeg = configure_ffmpeg()
    import torch
    import torchaudio
    import whisper
    from stable_whisper import WhisperResult

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu.")
    torch.hub.set_dir(str(Path(__file__).parent / ".models" / "torchhub"))
    mms = args.model == "mms-fa"
    bundle = torchaudio.pipelines.MMS_FA if mms else torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
    labels = bundle.get_labels(star=None) if mms else bundle.get_labels()
    dictionary = {label: index for index, label in enumerate(labels)}
    words = [word for group in line_words for word in group]
    encoded = ([re.sub("[^a-z]", "", word.lower()) for word in words] if mms
               else [word.replace("\u2019", "'").upper() for word in words])
    separator = "" if mms else "|"
    targets = [dictionary[letter] for letter in separator.join(encoded)]

    started = perf_counter()
    model = (bundle.get_model(with_star=False) if mms else bundle.get_model()).to(device).eval()
    if device == "cuda":
        torch.cuda.synchronize()
    loaded = perf_counter()
    waveform = torch.from_numpy(whisper.load_audio(str(args.audio.resolve()), sr=bundle.sample_rate))
    duration = waveform.numel() / bundle.sample_rate
    with torch.inference_mode():
        if args.emission_chunk_seconds:
            # Both pinned bundles use a 320-sample stride and 400-sample
            # receptive field at 16 kHz. Keep the global feature grid while
            # adding one second of context at each chunk edge. No lyric or
            # reference boundaries are used to choose chunks.
            if args.emission_chunk_seconds < 2 or bundle.sample_rate != 16000:
                parser.error("Chunking requires >=2 seconds and a 16 kHz bundle")
            stride, receptive, context = 320, 400, 16000
            step = args.emission_chunk_seconds * bundle.sample_rate
            total_frames = (waveform.numel() - receptive) // stride + 1
            chunks = []
            for start in range(0, waveform.numel(), step):
                first_frame = start // stride
                wanted = min(step // stride, total_frames - first_frame)
                if wanted <= 0:
                    break
                left = max(0, start - context)
                right = min(waveform.numel(), start + step + context)
                piece, _ = model(waveform[left:right].unsqueeze(0).to(device))
                offset = (start - left) // stride
                chunks.append(piece[:, offset:offset + wanted].clone())
                del piece
            emission = torch.cat(chunks, dim=1)
            if emission.shape[1] != total_frames:
                parser.error("Chunked emissions failed to preserve the global feature grid")
        else:
            emission, _ = model(waveform.unsqueeze(0).to(device))
        emission = emission.log_softmax(dim=-1)
        token_tensor = torch.tensor([targets], dtype=torch.int32, device=device)
        aligned, scores = torchaudio.functional.forced_align(emission, token_tensor, blank=0)
        spans = torchaudio.functional.merge_tokens(aligned[0], scores[0].exp(), blank=0)
    if [span.token for span in spans] != targets:
        parser.error("CTC output did not preserve the supplied token sequence.")

    seconds_per_frame = duration / emission.shape[1]
    word_results, offset = [], 0
    for original, token_text in zip(words, encoded):
        word_spans = spans[offset:offset + len(token_text)]
        weight = sum(span.end - span.start for span in word_spans)
        word_results.append({
            "word": original,
            "start": word_spans[0].start * seconds_per_frame,
            "end": word_spans[-1].end * seconds_per_frame,
            "probability": sum(span.score * (span.end - span.start) for span in word_spans) / weight,
        })
        offset += len(token_text) + len(separator)
    segments, offset = [], 0
    for text, group in zip(lines, line_words):
        timing = word_results[offset:offset + len(group)]
        segments.append({"text": text, "start": timing[0]["start"], "end": timing[-1]["end"], "words": timing})
        offset += len(group)
    if device == "cuda":
        torch.cuda.synchronize()
    finished = perf_counter()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Use the common result object only for subtitle formatting. Do not refine or
    # silence-adjust the CTC boundaries with stable-ts; evaluate the raw CTC path.
    result = WhisperResult({"segments": segments}, force_order=False, check_sorted=True)
    result.save_as_json(str(args.output_dir / "alignment.json"))
    result.to_srt_vtt(str(args.output_dir / "alignment.srt"), word_level=False)
    summary = {
        "model": "MMS_FA" if mms else "WAV2VEC2_ASR_BASE_960H", "backend": "torchaudio CTC forced_align",
        "checkpoint": bundle._path,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "torch_version": torch.__version__, "torchaudio_version": torchaudio.__version__,
        "device": device, "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "ffmpeg": ffmpeg, "language": "en",
        "audio": str(args.audio.resolve()), "lyrics": str(args.lyrics.resolve()),
        "model_load_seconds": round(loaded - started, 3),
        "alignment_seconds": round(finished - loaded, 3), "segments": len(segments),
        "duration_seconds": duration,
        "emission_chunk_seconds": args.emission_chunk_seconds,
        "emission_context_seconds": 1 if args.emission_chunk_seconds else 0,
    }
    (args.output_dir / "run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
