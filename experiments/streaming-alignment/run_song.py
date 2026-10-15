"""Actual local Whisper worker. Receives audio + plain lyrics; never references."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

from engine import Config, PositionTracker, ReceivedWindow, audio_info, packets
from recovery import HERE, append_event, atomic_json, sha256, utc_now


def run(audio, lyrics, output, config, checkpoint, deadline=None):
    import numpy as np
    import torch
    import whisper

    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires the existing local CUDA environment")
    torch.set_num_threads(4)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    lines = [line.strip() for line in lyrics.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    tracker = PositionTracker(lines, config)
    info = audio_info(audio)
    output.mkdir(parents=True, exist_ok=True)
    event_path = output / "events.jsonl"
    event_path.write_text("", encoding="utf-8")
    metadata = {"schema_version": 1, "status": "running", "started_at": utc_now(),
                "pid": os.getpid(), "config": config.as_dict(), "audio": str(audio.resolve()),
                "lyrics": str(lyrics.resolve()), "input_hashes": {"audio": sha256(audio), "lyrics": sha256(lyrics)},
                "checkpoint_sha256": sha256(checkpoint), "audio_info": info,
                "python": platform.python_version(), "torch": torch.__version__,
                "whisper": importlib.metadata.version("openai-whisper"),
                "gpu": torch.cuda.get_device_name(0), "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory,
                "availability_clock": "preloaded model; FIFO simulated stream clock, packet endpoint + measured service and backlog",
                "resampling": "independent received 1-second packets; zero padding at packet edges"}
    atomic_json(output / "run.json", metadata)
    torch.cuda.synchronize()
    started = perf_counter()
    # Local path prevents any automatic checkpoint download. Use all alignment
    # heads provided by Whisper when loading a local file; record this explicitly.
    model = whisper.load_model(str(checkpoint), device="cuda")
    model.set_alignment_heads(whisper._ALIGNMENT_HEADS["base.en"])
    torch.cuda.synchronize()
    metadata["model_load_seconds"] = perf_counter() - started
    started = perf_counter()
    model.transcribe(np.zeros(16000, dtype=np.float32), language="en", temperature=0,
                     condition_on_previous_text=False, word_timestamps=True, verbose=None, fp16=True)
    torch.cuda.synchronize()
    metadata["zero_audio_warmup_seconds"] = perf_counter() - started
    torch.cuda.reset_peak_memory_stats()
    window = ReceivedWindow(config.window_seconds)
    previous_available, next_inference, sequence, error_count = 0.0, config.stride_seconds, 0, 0
    pending_preprocess = 0.0
    processing_started = perf_counter()
    source = iter(packets(audio))
    while True:
        tick = perf_counter()
        try:
            endpoint, pcm = next(source)
        except StopIteration:
            break
        window.accept(endpoint, pcm)
        pending_preprocess += perf_counter() - tick
        if endpoint + 1e-6 < next_inference and endpoint + 1e-6 < info["duration_seconds"]:
            continue
        if deadline and __import__('datetime').datetime.now(__import__('datetime').timezone.utc).timestamp() >= deadline:
            raise TimeoutError("Absolute job deadline reached")
        start, received = window.snapshot()
        rms = float(np.sqrt(np.mean(received[-min(len(received), 16000):] ** 2)))
        torch.cuda.synchronize()
        inference_started = perf_counter()
        error = None
        transcript = ""
        words = []
        try:
            if rms < config.silence_rms:
                prediction = {"line_index": None, "reason": "silence", "boundary": None, "revisions": [],
                              "lexical_support": None, "alignment_score": None}
            else:
                result = model.transcribe(received, language="en", temperature=0,
                                          condition_on_previous_text=False, word_timestamps=True,
                                          verbose=None, fp16=True, beam_size=None)
                transcript = result["text"]
                for segment in result["segments"]:
                    if segment.get("avg_logprob", 0) < -1.0 or segment.get("no_speech_prob", 0) > 0.6:
                        continue
                    words.extend({"text": word["word"], "start": start + word["start"], "end": start + word["end"]}
                                 for word in segment.get("words", []))
                prediction = tracker.select(words, endpoint)
        except Exception as exc:
            error_count += 1
            error = f"{type(exc).__name__}: {exc}"
            prediction = {"line_index": None, "reason": "inference_error", "boundary": None, "revisions": [],
                          "lexical_support": None, "alignment_score": None}
        torch.cuda.synchronize()
        elapsed = perf_counter() - inference_started
        service = elapsed + pending_preprocess
        if service > 120:
            raise TimeoutError(f"Inference service exceeded 120 s budget ({service:.3f} s); timing invalid, possibly suspended host")
        inference_start = max(endpoint, previous_available)
        available = inference_start + service
        event = {"stream_id": output.name, "sequence": sequence, "prefix_end": endpoint,
                 "window_start": max(0.0, start), "window_end": endpoint,
                 "inference_start": inference_start, "inference_seconds": elapsed,
                 "preprocess_seconds": pending_preprocess, "service_seconds": service,
                 "queue_seconds": inference_start - endpoint, "available_at": available,
                 "emitted_at": utc_now(), "rms_last_second": rms, "transcript": transcript,
                 "words": words, "error": error, **prediction}
        append_event(event_path, event)
        previous_available, pending_preprocess = available, 0.0
        sequence += 1
        next_inference += config.stride_seconds
        if sequence % 10 == 0:
            atomic_json(output / "progress.json", {"sequence": sequence, "prefix_end": endpoint,
                                                    "available_at": available, "updated_at": utc_now()})
    metadata.update(status="complete", finished_at=utc_now(), events=sequence, inference_errors=error_count,
                    processing_wall_seconds=perf_counter() - processing_started,
                    peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),
                    first_prediction_available_at=None)
    events = [json.loads(line) for line in event_path.read_text(encoding="utf-8").splitlines()]
    metadata["first_prediction_available_at"] = next((e["available_at"] for e in events if e["line_index"] is not None), None)
    metadata["events_sha256"] = sha256(event_path)
    atomic_json(output / "run.json", metadata)
    print(json.dumps({"status": "complete", "events": sequence, "errors": error_count,
                      "output": str(output), "seconds": metadata["processing_wall_seconds"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--lyrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window", type=int, default=20)
    parser.add_argument("--deadline-epoch", type=float)
    args = parser.parse_args()
    weights = HERE.parent / "lyrics-alignment/.models/base.en.pt"
    if not weights.is_file():
        parser.error(f"Existing local checkpoint missing: {weights}")
    try:
        run(args.audio, args.lyrics, args.output, Config(window_seconds=args.window), weights, args.deadline_epoch)
    except Exception as exc:
        atomic_json(args.output / "failure.json", {"status": "failed", "error": f"{type(exc).__name__}: {exc}", "at": utc_now()})
        raise


if __name__ == "__main__":
    main()
