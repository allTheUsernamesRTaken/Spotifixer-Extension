"""One configuration-driven training entry point, including tiny fits and profiling."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
import yaml

from .common import load_config, write_json
from .data import LineDataset, make_loader, read_manifest
from .evaluate import audio_dependence, evaluate, autocast
from .model import AcousticModel, ctc_losses, line_logits


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return os.environ.get("SPOTIFIXER_COMMIT", "unknown")


def save_checkpoint(path, state):
    temp = path.with_name(path.name + ".tmp")
    torch.save(state, temp)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    run = args.run_dir
    run.mkdir(parents=True, exist_ok=True)
    config_path = run / "config.yaml"
    if config_path.exists():
        if not args.resume:
            raise FileExistsError("Existing run: use --resume or a new run directory")
        if load_config(config_path) != config:
            raise ValueError("Resume config differs from the saved run config")
    else:
        if args.resume:
            raise FileNotFoundError("No run to resume")
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        # A normal run data snapshot keeps an ongoing download from changing its cohort.
        manifest = read_manifest(config["data"]["manifest"])
        manifest["songs"] = [s for s in manifest["songs"] if s["status"] == "ready"]
        write_json(run / "data.json", manifest)
    torch.set_num_threads(config["train"]["cpu_threads"])
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not config["train"].get("allow_cpu", False):
        raise RuntimeError("GPU training requires a SLURM GPU allocation")
    if device.type == "cuda" and not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run GPU work through SLURM")
    manifest = read_manifest(run / "data.json")
    tiny = config["mode"] == "tiny"
    train = LineDataset(manifest, config["data"]["root"], "train", config["data"]["prime_seconds"],
                        config["data"]["tiny_lines"] if tiny else None)
    valid = train if tiny else LineDataset(manifest, config["data"]["root"], "dev", config["data"]["prime_seconds"])
    if not len(train) or not len(valid):
        raise ValueError("Need nonempty training and evaluation cohorts")
    loader = make_loader(train, config["loader"], config["seed"])
    valid_loader = make_loader(valid, config["loader"], config["seed"], False)
    model = AcousticModel(config["model"], config["seed"]).to(device)
    settings = config["train"]
    optimizer = torch.optim.AdamW([
        dict(params=model.encoder.parameters(), lr=settings["encoder_lr"]),
        dict(params=model.ctc.parameters(), lr=settings["head_lr"])], weight_decay=settings["weight_decay"])
    max_steps = settings.get("max_steps") or settings["epochs"] * len(loader)
    step, epoch_start, next_batch, best, prior_elapsed = 0, 0, 0, float("inf"), 0.
    if args.resume:
        state = torch.load(run / "latest.pt", map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step, epoch_start, next_batch = state["step"], state["epoch"], state["next_batch"]
        best, prior_elapsed = state["best"], state["elapsed_seconds"]
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"].cpu())
    stop = {"requested": False}
    for kind in (signal.SIGTERM, signal.SIGINT, getattr(signal, "SIGUSR1", signal.SIGTERM)):
        signal.signal(kind, lambda *_: stop.update(requested=True))
    started = time.monotonic()
    writer = SummaryWriter(str(run / "tensorboard"), purge_step=step if args.resume else None)
    metadata = dict(status="running", config=str(args.config), git_commit=git_commit(),
                    hypothesis=config["hypothesis"], seed=config["seed"],
                    slurm_job_id=os.environ.get("SLURM_JOB_ID"), pid=os.getpid(),
                    torch=torch.__version__, cuda=torch.version.cuda,
                    train_examples=len(train), evaluation_examples=len(valid),
                    evaluation_cohort="training_memorization" if tiny else "full_available_dev",
                    train_songs=len({r["id"] for r in train.rows}),
                    train_input_hours=sum(r["end"]-r["start"] for r in train.rows)/16000/3600,
                    train_supervised_hours=sum(r["right"]-r["left"] for r in train.rows)/16000/3600,
                    rejected_train=dict(train.rejected), rejected_dev=dict(valid.rejected),
                    parameters=sum(p.numel() for p in model.parameters()),
                    started_at=datetime.now(timezone.utc).isoformat())
    write_json(run / "run.json", metadata)
    times = dict(data_wait=0., transfer=0., forward_backward=0., optimizer=0., evaluation=0., checkpoint=0.)
    examples, input_samples, padded_samples = 0, 0, 0
    history = []
    history_path = run / "metrics.jsonl"
    if args.resume and history_path.exists():
        history = [json.loads(line) for line in history_path.read_text().splitlines() if json.loads(line)["step"] <= step]
        history_path.write_text("".join(json.dumps(r)+"\n" for r in history), encoding="utf-8")

    def checkpoint(epoch, batch, best_only=False, metrics=None):
        begin = time.monotonic()
        state = dict(model=model.state_dict(), step=step, config=config, evaluation=metrics)
        if best_only:
            save_checkpoint(run / "best.pt", state)
        else:
            state.update(optimizer=optimizer.state_dict(), epoch=epoch, next_batch=batch, best=best,
                         elapsed_seconds=prior_elapsed+time.monotonic()-started,
                         python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                         torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state() if device.type == "cuda" else None)
            save_checkpoint(run / "latest.pt", state)
        times["checkpoint"] += time.monotonic()-begin

    def score():
        nonlocal best
        begin = time.monotonic()
        try:
            result = evaluate(model, valid_loader, device, settings["precision"],
                              should_stop=lambda: stop["requested"] or time.monotonic()-started >= settings["max_seconds"])
        except InterruptedError:
            stop["requested"] = True
            times["evaluation"] += time.monotonic()-begin
            return None
        if tiny and result["cer"] <= settings["tiny_cer"]:
            result["audio_dependence"] = audio_dependence(model, train, device, settings["precision"])
        times["evaluation"] += time.monotonic()-begin
        if result["loss"] < best:
            best = result["loss"]
            checkpoint(epoch, next_batch, True, result)
        return result

    model.train()
    epoch = epoch_start
    reason = "scheduled_budget"
    last_metrics = None
    profile = config["mode"] == "profile"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    # Initial evaluation anchors the loss curve; profile separately times one real pass.
    if not args.resume and not profile:
        last_metrics = score()
        if last_metrics is not None:
            row = dict(step=0, epoch=0, evaluation=last_metrics, elapsed_seconds=time.monotonic()-started)
            history.append(row)
            with history_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row)+"\n")
            for k in ("loss", "cer", "blank_fraction"):
                writer.add_scalar("evaluation/"+k, last_metrics[k], 0)
        checkpoint(0, 0)
    reached_gate = False
    profile_epochs = []
    for epoch in range(epoch_start, settings["epochs"]):
        loader.batch_sampler.epoch = epoch
        iterator = iter(loader)
        epoch_started = time.monotonic()
        epoch_steps, epoch_examples, epoch_inputs, epoch_padding = 0, 0, 0, 0
        epoch_times = dict(times)
        for batch_index in range(len(loader)):
            begin = time.monotonic()
            batch = next(iterator)
            times["data_wait"] += time.monotonic()-begin
            if epoch == epoch_start and batch_index < next_batch:
                continue
            if stop["requested"] or time.monotonic()-started >= settings["max_seconds"] or step >= max_steps:
                reason = "signal_or_time_limit" if step < max_steps else "scheduled_budget"
                break
            begin = time.monotonic()
            pcm = batch["pcm"].to(device, non_blocking=True)
            sync(device)
            times["transfer"] += time.monotonic()-begin
            scale = min(1., (step+1)/max(1, settings["warmup_steps"]))
            progress = max(0, step-settings["warmup_steps"])/max(1, max_steps-settings["warmup_steps"])
            scale *= settings["min_lr_ratio"] + (1-settings["min_lr_ratio"]) * .5 * (1+math.cos(math.pi*min(1., progress)))
            for group, base in zip(optimizer.param_groups, (settings["encoder_lr"], settings["head_lr"])):
                group["lr"] = base * scale
            optimizer.zero_grad(set_to_none=True)
            begin = time.monotonic()
            with autocast(device, settings["precision"]):
                logits = line_logits(model(pcm, batch["main_frames"]), batch)
            loss = ctc_losses(logits, batch).mean()
            loss.backward()
            sync(device)
            times["forward_backward"] += time.monotonic()-begin
            begin = time.monotonic()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"])
            if not torch.isfinite(norm):
                raise ValueError("Nonfinite gradient norm")
            optimizer.step()
            sync(device)
            times["optimizer"] += time.monotonic()-begin
            step += 1
            next_batch = batch_index+1
            n = len(batch["rows"])
            examples += n
            input_samples += batch["input_samples"]
            padded_samples += batch["padded_samples"]
            epoch_steps += 1
            epoch_examples += n
            epoch_inputs += batch["input_samples"]
            epoch_padding += batch["padded_samples"]
            if step % settings["log_every"] == 0:
                writer.add_scalar("train/loss", float(loss.detach()), step)
                writer.add_scalar("train/gradient_norm", float(norm), step)
                writer.add_scalar("train/encoder_lr", optimizer.param_groups[0]["lr"], step)
                writer.add_scalar("train/padding_fraction", 1-batch["input_samples"]/batch["padded_samples"], step)
            should_score = not profile and (step % settings["eval_every"] == 0 or step == max_steps)
            if should_score:
                last_metrics = score()
                if last_metrics is None:
                    reason = "signal_or_time_limit"
                    break
                row = dict(step=step, epoch=epoch+next_batch/len(loader), train_loss=float(loss.detach()),
                           evaluation=last_metrics, elapsed_seconds=prior_elapsed+time.monotonic()-started)
                history.append(row)
                with history_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row)+"\n")
                print(json.dumps(row), flush=True)
                for k in ("loss", "cer", "blank_fraction"):
                    writer.add_scalar("evaluation/"+k, last_metrics[k], step)
                writer.flush()
                if tiny and last_metrics["cer"] <= settings["tiny_cer"]:
                    controls = last_metrics["audio_dependence"]
                    reached_gate = controls["correct_beats_wrong"] == 1. and controls["correct_beats_zero"] == 1.
            if should_score or step % settings["checkpoint_every"] == 0:
                checkpoint(epoch, next_batch)
            if reached_gate:
                reason = "tiny_memorization_and_audio_dependence_passed"
                break
        if epoch_steps:
            elapsed = time.monotonic()-epoch_started
            profile_row = dict(epoch=epoch, steps=epoch_steps, examples=epoch_examples,
                               elapsed_seconds=elapsed, examples_per_second=epoch_examples/elapsed,
                               input_audio_hours=epoch_inputs/16000/3600,
                               padding_fraction=1-epoch_inputs/epoch_padding,
                               times={k:times[k]-epoch_times[k] for k in times},
                               complete_pass=epoch_examples == len(train))
            profile_epochs.append(profile_row)
            if profile:
                print(json.dumps({"profile_epoch":profile_row}), flush=True)
        if reached_gate or stop["requested"] or time.monotonic()-started >= settings["max_seconds"] or step >= max_steps:
            break
        next_batch = 0
    checkpoint(epoch, next_batch)
    total_elapsed = prior_elapsed+time.monotonic()-started
    result = dict(**metadata, status="interrupted" if stop["requested"] else "complete",
                  stop_reason=reason, step=step, elapsed_seconds=total_elapsed,
                  best_evaluation_loss=best if math.isfinite(best) else None,
                  last_evaluation=last_metrics, tiny_passed=reached_gate,
                  measured_epochs=profile_epochs if profile else [], timings_seconds=times,
                  examples_processed=examples, peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3 if device.type == "cuda" else 0.)
    write_json(run / "run.json", result)
    writer.close()
    print(json.dumps({k: result[k] for k in ("status", "stop_reason", "step", "elapsed_seconds", "tiny_passed", "peak_gpu_gib")}), flush=True)


if __name__ == "__main__":
    main()
