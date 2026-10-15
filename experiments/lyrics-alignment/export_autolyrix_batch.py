"""Export every utterance in the batch CTM, retaining unknown-word diagnostics."""
import json
from pathlib import Path
import subprocess
import sys
from prepare_autolyrix import SAMPLES

root = Path(__file__).resolve().parent
batch = root / "results/autolyrix-batch"
rows = [line.split() for line in (batch / "ctm").read_text().splitlines()]
for sample, dataset in SAMPLES:
    out = root / ("results/autolyrix" if dataset == "csd" else "results/jamendo/autolyrix") / sample
    out.mkdir(parents=True, exist_ok=True)
    chosen = [row for row in rows if row[0] == sample]
    if not chosen:
        raise ValueError("No fresh CTM for " + sample)
    (out / "words.txt").write_text("\n".join(f"{row[2]} {float(row[2]) + float(row[3]):.6f} {row[4]}" for row in chosen))
    (out / "run.json").write_text((batch / "run.json").read_text())
    subprocess.run([sys.executable, str(root / "convert_autolyrix.py"), "--lyrics",
                    str(root / f"input/{dataset}/{sample}/lyrics.txt"), "--output-dir", str(out)], check=True)
