"""Python 2.7 inside the released image; audio and plain text TSV only."""
from __future__ import print_function
import os
import shutil
import sys
from PreProcessing import M4AtoWAV16k, GetLyrics

rows = {"text": [], "wav.scp": [], "utt2spk": [], "spk2utt": []}
for line in open(sys.argv[1]):
    name, audio, lyrics = line.rstrip("\n").split("\t")
    wavfile = "wavfiles/" + name + ".wav"
    M4AtoWAV16k(audio, wavfile)
    text = GetLyrics(lyrics)
    rows["text"].append(name + " " + text)
    rows["wav.scp"].append(name + " " + wavfile)
    rows["utt2spk"].append(name + " " + name)
    rows["spk2utt"].append(name + " " + name)
for name, values in rows.items():
    with open("data/test/" + name, "w") as handle:
        handle.write("\n".join(sorted(values)) + "\n")
for name in ("feats.scp", "cmvn.scp"):
    path = "data/test/" + name
    if os.path.exists(path):
        os.remove(path)
print("Prepared", len(rows["text"]), "complete recordings; no reference boundaries read")
