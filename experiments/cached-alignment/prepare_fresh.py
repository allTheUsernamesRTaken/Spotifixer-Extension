"""Freeze eight previously unused English artist groups before new inference."""
import json
from pathlib import Path
import sys
import urllib.parse
import subprocess
from prepare_nus import ROOT,HERE,atomic_json,sha256,utc_now
sys.path.insert(0,str(HERE.parent/"streaming-alignment"))
from prepare_evaluation import get_bytes,DEVELOPMENT
from align import configure_ffmpeg


if __name__ == "__main__":
    old = json.loads((HERE.parent/"streaming-alignment/configs/evaluation-selection.json").read_text())
    metadata = HERE.parent/"streaming-alignment/input/evaluation/metadata.jsonl"
    if sha256(metadata) != old["metadata_sha256"]:
        raise ValueError("Pinned metadata changed")
    rows = [json.loads(x) for x in metadata.read_text().splitlines()]
    excluded = DEVELOPMENT|{s["name"] for s in old["songs"]}
    artists = {r["artist"].casefold() for r in rows if r["name"] in excluded}
    selected = [r for r in sorted(rows,key=lambda r:r["name"]) if r["language"]=="en"
                and r["name"] not in excluded and r["artist"].casefold() not in artists][:8]
    if len(selected)!=8 or len({r["artist"].casefold() for r in selected})!=8:
        raise ValueError("Eight distinct unused artists required")
    config_dir = HERE/"configs"
    selection_file = config_dir/"fresh-selection.json"
    base = f"https://huggingface.co/datasets/jamendolyrics/jamendolyrics/resolve/{old['revision']}/subsets/en/"
    if not selection_file.exists():
        atomic_json(selection_file,{"selected_at":utc_now(),"revision":old["revision"],"metadata_sha256":sha256(metadata),
                    "selection_rule":"First eight names in pinned English metadata excluding every prior recording and its artist; no result-based exclusions",
                    "pretraining_overlap":"unknown","songs":[{"id":f"fresh{i:02d}","name":r["name"],"artist":r["artist"],
                    "title":r["title"],"license":r["license_type"],"source":r["url"]} for i,r in enumerate(selected,1)]})
    selection = json.loads(selection_file.read_text())
    if [s["name"] for s in selection["songs"]] != [r["name"] for r in selected]:
        raise ValueError("Existing frozen selection differs")
    config = {"split":"eight fresh artist groups frozen before new inference; pretraining overlap unknown","jobs":[]}
    downloaded = 0
    for song,row in zip(selection["songs"],selected):
        directory = HERE/"input/fresh"/song["id"]
        directory.mkdir(parents=True,exist_ok=True)
        mp3 = directory/"audio.mp3"
        url = base+urllib.parse.quote(row["file_name"],safe="/")
        if not mp3.exists():
            data = get_bytes(url,64*1024**2)
            downloaded += len(data)
            if downloaded > 1024**3: raise ValueError("Fresh-data download cap exceeded")
            mp3.write_bytes(data)
        wav = directory/"audio.wav"
        if not wav.exists():
            subprocess.run([configure_ffmpeg(),"-hide_banner","-loglevel","error","-i",str(mp3),"-ar","44100","-ac","1",str(wav)],check=True)
        (directory/"lyrics.txt").write_text("\n".join(line["text"] for line in row["lines"]),encoding="utf-8")
        atomic_json(directory/"reference.json",row["lines"])
        song.update(audio_url=url,mp3_sha256=sha256(mp3),wav_sha256=sha256(wav),lyrics_sha256=sha256(directory/"lyrics.txt"),reference_sha256=sha256(directory/"reference.json"))
        config["jobs"].append({"id":song["id"],"audio":wav.relative_to(ROOT).as_posix(),"lyrics":(directory/"lyrics.txt").relative_to(ROOT).as_posix(),
                               "reference":(directory/"reference.json").relative_to(ROOT).as_posix(),"title":song["artist"]+" — "+song["title"],"provenance":song["source"]+"; "+song["license"]})
    selection.update(prepared_at=utc_now(),downloaded_bytes_this_invocation=downloaded)
    atomic_json(selection_file,selection)
    atomic_json(config_dir/"fresh.json",config)
    print(json.dumps({"songs":len(selected),"downloaded_bytes":downloaded,"selection":str(selection_file)}))
