"""Plot empirical line-start error distributions from the complete song evaluations."""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
PANELS = [
    ("Unseparated music mixes", "jamendo", [
        ("autolyrix", "AutoLyrixAlign", "#0072B2"),
        ("base.en", "Whisper base.en", "#666666"),
        ("mms-fa", "MMS-FA", "#CC79A7"),
        ("sofa", "SOFA English", "#E69F00"),
        ("stars", "STARS bilingual", "#009E73"),
    ]),
    ("Vocal separation and automatic refinement", "jamendo-vocals", [
        ("autolyrix", "AutoLyrixAlign (original mix)", "#0072B2"),
        ("base.en", "Separated vocals + Whisper", "#666666"),
        ("sofa", "Separated vocals + SOFA", "#CC79A7"),
        ("whisper-sofa", "Whisper coarse + vocals + SOFA", "#E69F00"),
        ("whisper-stars", "Whisper coarse + vocals + STARS", "#009E73"),
    ]),
]
fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.7), sharey=True)
for axis, (title, suite, models) in zip(axes, PANELS):
    for model, label, color in models:
        folder = "jamendo" if model == "autolyrix" else suite
        data = json.loads((ROOT / f"results/{folder}/{model}/evaluation.json").read_text())
        errors = sorted(abs(line["start_error_ms"]) for sample in data["samples"] for line in sample["per_line"])
        axis.step(np.maximum(errors, 0.001), (np.arange(len(errors)) + 1) / len(errors) * 100,
                  where="post", label=label, color=color, linewidth=1.7)
    axis.axvline(250, color="#333333", linewidth=1, linestyle="--")
    axis.text(275, 6, "250 ms", fontsize=8)
    axis.set_xscale("log")
    axis.set_xlim(10, 100000)
    axis.set_ylim(0, 101)
    axis.set_xticks([10, 100, 1000, 10000, 100000], ["10 ms", "100 ms", "1 s", "10 s", "100 s"])
    axis.grid(alpha=0.18)
    axis.set_title(title, fontsize=11)
    axis.set_xlabel("Absolute line-start error (log scale)")
    axis.legend(loc="lower right", fontsize=7.5, framealpha=0.95)
axes[0].set_ylabel("Lyric lines within this error (%)")
fig.suptitle("Two full Jamendo songs, 114 lyric lines; all lines retained", fontsize=12)
fig.text(0.5, 0.01, "Small feasibility sample; reference boundaries were used only for evaluation.", ha="center", fontsize=9)
fig.tight_layout(rect=(0, 0.04, 1, 0.95))
fig.savefig(ROOT / "singing_alignment_errors.png", dpi=180)
print("Saved singing_alignment_errors.png")
