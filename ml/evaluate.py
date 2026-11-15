"""Shared, character-weighted evaluation for complete selected cohorts."""
import argparse
import json
from pathlib import Path

import torch

from .common import load_config, write_json
from .data import LABELS, LineDataset, collate, make_loader, read_manifest
from .model import AcousticModel, ctc_losses, line_logits


def edit_distance(left, right):
    previous = list(range(len(right)+1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1]+1, previous[j]+1, previous[j-1]+(a != b)))
        previous = current
    return previous[-1]


def autocast(device, precision):
    return torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16,
                          enabled=precision == "bf16" and torch.device(device).type == "cuda")


def predict(model, batch, device, precision):
    with autocast(device, precision):
        return line_logits(model(batch["pcm"].to(device, non_blocking=True), batch["main_frames"]), batch)


@torch.inference_mode()
def evaluate(model, loader, device, precision="bf16", details=False, should_stop=None):
    was_training = model.training
    model.eval()
    total_loss, errors, characters, count, blank_frames, frames = 0., 0, 0, 0, 0, 0
    predictions = []
    for batch in loader:
        if should_stop is not None and should_stop():
            model.train(was_training)
            raise InterruptedError("Evaluation interrupted; no partial cohort score is reported")
        logits = predict(model, batch, device, precision)
        losses = ctc_losses(logits, batch)
        total_loss += float(losses.sum())
        tokens = logits.argmax(-1).cpu()
        for i, row in enumerate(batch["rows"]):
            path = tokens[i, :int(batch["lengths"][i])]
            decoded = "".join(LABELS[t] for t in torch.unique_consecutive(path).tolist() if t)
            reference = row["canonical_text"]
            errors += edit_distance(decoded, reference)
            characters += len(reference)
            blank_frames += int((path == 0).sum())
            frames += len(path)
            count += 1
            if details:
                predictions.append(dict(id=row["id"], line=row["index"], reference=reference,
                                        prediction=decoded, ctc_loss=float(losses[i])))
    model.train(was_training)
    if not count:
        raise ValueError("Cannot evaluate an empty cohort")
    result = dict(loss=total_loss/count, cer=errors/characters, errors=errors,
                  characters=characters, examples=count, blank_fraction=blank_frames/frames)
    if details:
        result["predictions"] = predictions
    return result


@torch.inference_mode()
def audio_dependence(model, dataset, device, precision):
    """Negative controls for tiny memorization, never a generalization metric."""
    was_training = model.training
    model.eval()
    rows = []
    for i in range(len(dataset)):
        example = dataset[i]
        batch = collate([example])
        correct = float(ctc_losses(predict(model, batch, device, precision), batch)[0])
        other = dataset[(i+1) % len(dataset)]["pcm"]
        width = example["pcm"].numel()
        wrong = other.repeat((width+other.numel()-1)//other.numel())[:width]
        losses = []
        for replacement in (wrong, torch.zeros_like(example["pcm"])):
            changed = {**batch, "pcm": replacement[None]}
            losses.append(float(ctc_losses(predict(model, changed, device, precision), changed)[0]))
        rows.append(dict(id=example["row"]["id"], line=example["row"]["index"],
                         correct=correct, wrong=losses[0], zero=losses[1]))
    model.train(was_training)
    return dict(correct_beats_wrong=sum(r["correct"] < r["wrong"] for r in rows)/len(rows),
                correct_beats_zero=sum(r["correct"] < r["zero"] for r in rows)/len(rows), rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = load_config(args.run / "config.yaml")
    torch.set_num_threads(config["train"]["cpu_threads"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AcousticModel(config["model"], config["seed"]).to(device)
    state = torch.load(args.run / args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    manifest = read_manifest(args.run / "data.json")
    tiny = config["mode"] == "tiny"
    dataset = LineDataset(manifest, config["data"]["root"], "train" if tiny else "dev",
                          config["data"]["prime_seconds"], config["data"]["tiny_lines"] if tiny else None)
    loader = make_loader(dataset, config["loader"], config["seed"], False)
    result = evaluate(model, loader, device, config["train"]["precision"], True)
    result.update(cohort="training_memorization" if tiny else "full_available_dev", checkpoint_step=state["step"])
    if tiny:
        result["audio_dependence"] = audio_dependence(model, dataset, device, config["train"]["precision"])
    write_json(args.output or args.run / "evaluation.json", result)
    print(json.dumps({k:v for k,v in result.items() if k not in ("predictions", "audio_dependence")}))


if __name__ == "__main__":
    main()
