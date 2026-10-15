"""Python 2.7 entry point inside the released AutoLyrixAlign Singularity image."""
from __future__ import print_function
import os
import sys
from PreProcessing import M4AtoWAV16k, GetLyrics

root = sys.argv[1]
samples = (("en001a", "csd"), ("en007a", "csd"), ("en017a", "csd"),
           ("jam01", "jamendo"), ("jam02", "jamendo"))
data = {"text": [], "wav.scp": [], "utt2spk": [], "spk2utt": []}
for sample, dataset in samples:
    wavfile = "wavfiles/" + sample + ".wav"
    M4AtoWAV16k(root + "/.tools/autolyrix-input/" + sample + ".wav", wavfile)
    lyrics = GetLyrics(root + "/.tools/autolyrix-input/" + sample + ".txt")
    data["text"].append(sample + " " + lyrics)
    data["wav.scp"].append(sample + " " + wavfile)
    data["utt2spk"].append(sample + " " + sample)
    data["spk2utt"].append(sample + " " + sample)
for name, rows in data.items():
    with open("data/test/" + name, "w") as handle:
        handle.write("\n".join(sorted(rows)) + "\n")
for name in ("feats.scp", "cmvn.scp"):
    path = "data/test/" + name
    if os.path.exists(path):
        os.remove(path)
print("Prepared", len(samples), "complete recordings without reference timings")
