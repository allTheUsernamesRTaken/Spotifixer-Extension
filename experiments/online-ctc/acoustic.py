"""Cache causal rolling-window CTC observations with measured compute cost.

Only received PCM is resampled; frame grid is global (20 ms). Every 240 ms
update has 240 ms of received right context. No annotation input is accepted.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from time import perf_counter
import wave
import math
import numpy as np
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "streaming-alignment"))
from engine import packets, audio_info
from recovery import atomic_json, sha256, process_lock, utc_now


def received_packets(audio, stride=.24):
    """Resample only samples available at an inference endpoint, never beyond it."""
    with wave.open(str(audio), "rb") as source:
        native, channels = source.getframerate(), source.getnchannels()
        if source.getsampwidth() != 2 or source.getcomptype() != "NONE":
            raise ValueError("PCM16 WAV required")
        packet_size = round(native * stride)
        if abs(packet_size / native - stride) > 1e-9:
            raise ValueError("Stride must lie on the input sample grid")
        divisor, total = math.gcd(native, 16000), 0
        while raw := source.readframes(packet_size):
            tick = perf_counter()
            values = np.frombuffer(raw, dtype="<i2").reshape(-1, channels)
            mono = values.astype(np.float32).mean(1) / 32768
            total += len(mono)
            pcm = resample_poly(mono, 16000 // divisor, native // divisor).astype(np.float32)
            yield total / native, pcm, perf_counter() - tick


def generate(audio, output, model_name, window_seconds=8, stride=0.24, right_context=0.24, deadline=None, separate=False, max_seconds=None, checkpoint_dir=None):
    import torch
    import torchaudio
    from backend import AcousticModel
    torch.set_num_threads(4)
    torch.manual_seed(0)
    output.mkdir(parents=True, exist_ok=False)
    import shutil
    source_dir = output / "source"
    source_dir.mkdir()
    for name in ("acoustic.py", "backend.py"):
        shutil.copyfile(HERE / name, source_dir / name)
    tick = perf_counter()
    backend = AcousticModel(model_name, separate=separate, checkpoint_dir=checkpoint_dir)
    checkpoint = backend.checkpoint
    meta = {"status": "running", "started_at": utc_now(), "audio": str(audio.resolve()),
            "audio_sha256": sha256(audio), "checkpoint_sha256": sha256(checkpoint),
            "source_sha256": sha256(Path(__file__)), "model": model_name, "window_seconds": window_seconds,
            "stride_seconds": stride, "right_context_seconds": right_context, "audio_info": audio_info(audio),
            "torch": torch.__version__, "torchaudio": torchaudio.__version__,
            "gpu": torch.cuda.get_device_name(0), "labels": backend.labels,
            "backend_sha256": sha256(HERE / "backend.py"), "separation": separate,
            "max_seconds": max_seconds}
    atomic_json(output / "run.json", meta)
    backend.infer(np.zeros(16000, dtype=np.float32))
    torch.cuda.synchronize()
    meta["load_warmup_seconds"] = perf_counter() - tick
    torch.cuda.reset_peak_memory_stats()
    audio_buffer = np.empty(0, dtype=np.float32)
    buffer_start = 0
    next_endpoint = int(stride * 16000)
    last_frame = -1
    emission_blocks, frame_blocks, updates = [], [], []
    offset = 0
    for packet_end, packet, preprocess in received_packets(audio, stride):
        audio_buffer = np.r_[audio_buffer, packet]
        received_samples = round(packet_end * 16000)
        while next_endpoint <= received_samples:
            if max_seconds and next_endpoint > max_seconds * 16000:
                break
            if deadline and datetime.now(timezone.utc).timestamp() >= deadline:
                raise TimeoutError("Absolute work-period deadline reached")
            left = max(0, next_endpoint - window_seconds * 16000)
            left = left // 320 * 320
            piece = audio_buffer[left-buffer_start:next_endpoint-buffer_start]
            tick = perf_counter()
            log_probs = backend.infer(piece)
            torch.cuda.synchronize()
            elapsed = perf_counter() - tick
            frame_ids = left // 320 + np.arange(len(log_probs))
            times = frame_ids * .02 + .0125
            keep = (frame_ids > last_frame) & (times <= next_endpoint / 16000 - right_context)
            selected = log_probs[keep]
            emission_blocks.append(selected)
            frame_blocks.append(times[keep])
            updates.append({"prefix_end": next_endpoint / 16000, "window_start": left / 16000,
                            "acoustic_seconds": elapsed, "preprocess_seconds": preprocess,
                            "offset": offset, "frames": int(keep.sum())})
            offset += int(keep.sum())
            if keep.any():
                last_frame = int(frame_ids[keep][-1])
            next_endpoint += int(stride * 16000)
            if len(updates) % 100 == 0:
                atomic_json(output / "progress.json", {"prefix_end": updates[-1]["prefix_end"], "updates": len(updates)})
        retain = max(0, next_endpoint - window_seconds * 16000) // 320 * 320
        audio_buffer = audio_buffer[retain-buffer_start:]
        buffer_start = retain
        if max_seconds and next_endpoint > max_seconds * 16000:
            break
    np.savez_compressed(output / "emissions.npz", log_probs=np.concatenate(emission_blocks), times=np.concatenate(frame_blocks))
    atomic_json(output / "updates.json", updates)
    meta.update(status="complete", finished_at=utc_now(), events=len(updates),
                peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),
                emissions_sha256=sha256(output / "emissions.npz"), updates_sha256=sha256(output / "updates.json"))
    atomic_json(output / "run.json", meta)
    print(json.dumps({"output": str(output), "events": len(updates), "compute_seconds": sum(x["acoustic_seconds"] for x in updates)}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audio", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", choices=["w2v", "mms", "singing", "adapted"], required=True)
    p.add_argument("--checkpoint-dir",type=Path)
    p.add_argument("--right-context", type=float, default=.24)
    p.add_argument("--window", type=int, default=8)
    p.add_argument("--stride", type=float, default=.24)
    p.add_argument("--separate", action="store_true")
    p.add_argument("--max-seconds", type=float)
    p.add_argument("--deadline", type=float)
    a = p.parse_args()
    with process_lock(HERE.parent / "streaming-alignment/results/gpu.lock"):
        generate(a.audio, a.output, a.model, window_seconds=a.window, stride=a.stride,
                 right_context=a.right_context, deadline=a.deadline, separate=a.separate, max_seconds=a.max_seconds, checkpoint_dir=a.checkpoint_dir)
