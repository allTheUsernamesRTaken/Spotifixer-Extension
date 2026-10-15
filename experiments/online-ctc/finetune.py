"""Bounded raw-mix adaptation from model-generated timing supervision.

Trainer reads audio, plain lyrics and completed NUS predictions only. It never
opens reference annotations. Six old regression artists train; two distinct old
artists select a checkpoint by silver-label CTC loss. Fresh artist groups remain
outside adaptation. This is weak supervision, not human-timestamp training.
"""
import argparse
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import random
import re
import shutil
import sys
from time import perf_counter
import wave
import numpy as np
from scipy.signal import resample_poly
from acoustic import HERE,ROOT
from recovery import atomic_json,sha256,process_lock,utc_now


def normalize(text):
    # Match the released aligner's word normalization (internal apostrophes).
    return ' '.join(re.findall(r"[a-z]+(?:'[a-z]+)*",text.lower().replace("’","'")))


def dataset(jobs,vocab):
    examples,receipts,rejected = [],[],0
    for job in jobs:
        audio = ROOT/job["audio"]
        lyrics = ROOT/job["lyrics"]
        predicted = HERE.parent/"cached-alignment/results/nus-eight-v1/songs"/job["id"]
        alignment = predicted/"alignment.json"
        segments = json.loads(alignment.read_text())["segments"]
        words = [word for segment in segments for word in segment["words"]]
        supplied = normalize(lyrics.read_text(encoding="utf-8-sig"))
        if normalize(' '.join(word['word'] for word in words)) != supplied:
            raise ValueError("Silver word sequence differs from supplied plain lyrics")
        oov = {x["index"] for x in json.loads((predicted/"run.json").read_text()).get("unknown_words",[])}
        with wave.open(str(audio),"rb") as handle:
            rate,channels = handle.getframerate(),handle.getnchannels()
            waveform = np.frombuffer(handle.readframes(handle.getnframes()),dtype="<i2").reshape(-1,channels).astype(np.float32).mean(1)/32768
        divisor = math.gcd(rate,16000)
        waveform = resample_poly(waveform,16000//divisor,rate//divisor).astype(np.float32)
        count = 0
        for first in range(0,len(words),3):
            last = first+1
            while last<len(words) and last-first<12 and words[last]["end"]-words[first]["start"]<=5.5:
                last += 1
            selected = words[first:last]
            left = max(0.,selected[0]["start"]-.15,words[first-1]["end"] if first else 0.)
            right = min(len(waveform)/16000,selected[-1]["end"]+.15,words[last]["start"] if last<len(words) else len(waveform)/16000)
            text = normalize(' '.join(word['word'] for word in selected))
            if (not 1 <= right-left <=6 or not text or any(index in oov for index in range(first,last))
                or any(word["end"]<=word["start"] for word in selected)):
                rejected += 1; continue
            target = [vocab[c] for c in text.replace(' ','|')]
            pcm = waveform[round(left*16000):round(right*16000)].copy()
            if (len(pcm)-400)//320+1 < len(target)*2:
                rejected += 1; continue
            examples.append((pcm,target)); count += 1
        receipts.append({"id":job["id"],"audio_sha256":sha256(audio),"plain_lyrics_sha256":sha256(lyrics),
                         "silver_alignment_sha256":sha256(alignment),"examples":count})
    return examples,receipts,rejected


def main():
    import torch
    from transformers import Wav2Vec2ForCTC
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--steps",type=int,default=600)
    p.add_argument("--unfreeze-layers",type=int,choices=[2,6,12],default=2)
    p.add_argument("--learning-rate",type=float,default=1e-5)
    p.add_argument("--eval-every",type=int,default=200)
    p.add_argument("--deadline",type=float,required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    args.weights.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(Path(__file__),args.output/"finetune-source.py")
    torch.set_num_threads(4); torch.manual_seed(0); np.random.seed(0); random.seed(0)
    config = json.loads((HERE.parent/"streaming-alignment/configs/evaluation.json").read_text())
    vocab = json.loads((HERE/".models/singing/vocab.json").read_text())
    train,train_receipts,train_rejected = dataset(config["jobs"][:6],vocab)
    validation,val_receipts,val_rejected = dataset(config["jobs"][6:],vocab)
    # Fixed evenly spaced validation examples, chosen before any loss is observed.
    validation = [validation[i] for i in np.linspace(0,len(validation)-1,min(32,len(validation)),dtype=int)]
    model = Wav2Vec2ForCTC.from_pretrained(HERE/".models/singing",local_files_only=True,weights_only=True).cuda()
    model.requires_grad_(False)
    model.freeze_feature_encoder()
    for layer in model.wav2vec2.encoder.layers[-args.unfreeze_layers:]:
        layer.requires_grad_(True)
    model.lm_head.requires_grad_(True)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters,lr=args.learning_rate,weight_decay=.01)
    meta = {"status":"running","started_at":utc_now(),"pid":__import__('os').getpid(),"seed":0,
            "source_sha256":sha256(Path(__file__)),"base_checkpoint_sha256":sha256(HERE/".models/singing/pytorch_model.bin"),
            "training_supervision":"supplied plain lyrics and model-generated NUS word timings; no reference annotations read",
            "train":train_receipts,"validation":val_receipts,"train_examples":len(train),"validation_examples":len(validation),
            "rejected_training_crops":train_rejected,"rejected_validation_crops":val_rejected,
            "trainable_parameters":sum(p.numel() for p in parameters),"total_parameters":sum(p.numel() for p in model.parameters()),
            "unfrozen":f"last {args.unfreeze_layers} transformer blocks and CTC head","maximum_steps":args.steps,"batch_size":2,
            "learning_rate":args.learning_rate,"selection":f"lowest fixed silver-validation CTC loss every {args.eval_every} steps",
            "pretraining_overlap":"unknown","determinism":"seeded; CUDA kernel nondeterminism possible",
            "torch":torch.__version__,"gpu":torch.cuda.get_device_name(0),"deadline_epoch":args.deadline,
            "curves":[]}
    atomic_json(args.output/"manifest.json",meta)
    blank = model.config.pad_token_id
    def loss(batch):
        lengths = torch.tensor([len(x[0]) for x in batch],dtype=torch.long)
        values = np.zeros((len(batch),int(lengths.max())),dtype=np.float32)
        for i,(pcm,_) in enumerate(batch):
            values[i,:len(pcm)] = (pcm-pcm.mean())/np.sqrt(pcm.var()+1e-7)
        target = torch.tensor([t for _,target in batch for t in target],device="cuda",dtype=torch.long)
        target_lengths = torch.tensor([len(target) for _,target in batch],dtype=torch.long)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits = model(torch.from_numpy(values).cuda()).logits
        probabilities = logits.float().log_softmax(-1).transpose(0,1)
        frame_lengths = model._get_feat_extract_output_lengths(lengths)
        with torch.backends.cudnn.flags(enabled=False):
            return torch.nn.functional.ctc_loss(probabilities,target,frame_lengths,target_lengths,blank=blank,reduction="mean",zero_infinity=True)
    def validate():
        model.eval()
        with torch.inference_mode():
            values = [float(loss(validation[i:i+2])) for i in range(0,len(validation),2)]
        model.train()
        return float(np.mean(values))
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    initial = validate()
    meta["initial_silver_validation_loss"] = initial
    best = initial
    recent = []
    rng = random.Random(0)
    for step in range(1,args.steps+1):
        if datetime.now(timezone.utc).timestamp() >= args.deadline:
            meta["status"] = "deadline_stopped"; break
        rate = args.learning_rate*min(1.,step/20)*max(.1,1-step/(args.steps+20))
        for group in optimizer.param_groups: group["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        value = loss(rng.sample(train,2))
        if not torch.isfinite(value): raise ValueError("Nonfinite CTC training loss")
        value.backward()
        torch.nn.utils.clip_grad_norm_(parameters,1.)
        optimizer.step()
        recent.append(float(value.detach()))
        if step%20 == 0:
            row = {"step":step,"training_loss":float(np.mean(recent)),"elapsed_seconds":perf_counter()-start}
            recent = []
            if step%args.eval_every == 0 or step == args.steps:
                row["silver_validation_loss"] = validate()
                if row["silver_validation_loss"] < best:
                    best = row["silver_validation_loss"]
                    directory = args.weights/f"step{step:04d}"
                    model.save_pretrained(directory,safe_serialization=True)
                    shutil.copyfile(HERE/".models/singing/vocab.json",directory/"vocab.json")
                    meta["best_checkpoint"] = str(directory.resolve())
                    meta["best_checkpoint_sha256"] = sha256(directory/"model.safetensors")
                    meta["best_step"] = step
            meta["curves"].append(row)
            atomic_json(args.output/"manifest.json",meta)
            print(json.dumps(row),flush=True)
    else:
        meta["status"] = "complete"
    torch.cuda.synchronize()
    meta.update(finished_at=utc_now(),training_wall_seconds=perf_counter()-start,
                peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),best_silver_validation_loss=best)
    atomic_json(args.output/"manifest.json",meta)
    print(json.dumps({k:meta.get(k) for k in ["status","best_step","best_checkpoint","initial_silver_validation_loss","best_silver_validation_loss","training_wall_seconds","peak_gpu_allocated_bytes"]}),flush=True)


if __name__ == "__main__":
    with process_lock(HERE.parent/"streaming-alignment/results/gpu.lock"):
        try:
            main()
        except Exception as error:
            if "--output" in sys.argv:
                directory = Path(sys.argv[sys.argv.index("--output")+1])
                atomic_json(directory/"failure.json",{"status":"failed","at":utc_now(),"error":f"{type(error).__name__}: {error}"})
            raise
