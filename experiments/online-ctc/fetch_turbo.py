"""Pinned resumable local Whisper Turbo download, bounded to 4 GiB total traffic.

The work period has already downloaded ~0.5 GiB of other assets. No upload,
hosted inference, credentials or repository code is involved.
"""
import hashlib
import json
from pathlib import Path
import urllib.request
from fetch_singing import HERE

REVISION = "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf"
MODEL = "dropbox-dash/faster-whisper-large-v3-turbo"
DIRECTORY = HERE/".models/whisper-turbo"
FILES = [("config.json",2263,None),("preprocessor_config.json",340,None),
         ("tokenizer.json",2710337,None),("vocabulary.json",1068114,None),
         ("model.bin",1617884929,"e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da")]


if __name__ == "__main__":
    DIRECTORY.mkdir(parents=True,exist_ok=True)
    progress_file = DIRECTORY/"download.json"
    progress = json.loads(progress_file.read_text()) if progress_file.exists() else {"downloaded_bytes":0}
    receipts = []
    for name,size,expected in FILES:
        path = DIRECTORY/name
        url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
        if not path.exists():
            temporary = path.with_suffix(path.suffix+".partial")
            offset = temporary.stat().st_size if temporary.exists() else 0
            request = urllib.request.Request(url,headers={"Range":f"bytes={offset}-"} if offset else {})
            if offset < size:
                with urllib.request.urlopen(request,timeout=60) as response:
                    if offset and (response.status !=206 or not response.headers.get("Content-Range","").startswith(f"bytes {offset}-")):
                        raise ValueError("Server did not honor resume; preserved partial file")
                    with temporary.open("ab") as handle:
                        blocks = 0
                        while block := response.read(1024**2):
                            progress["downloaded_bytes"] += len(block)
                            if progress["downloaded_bytes"]>4*2**30 or handle.tell()+len(block)>size:
                                raise ValueError("Download size/budget exceeded")
                            handle.write(block); blocks += 1
                            if blocks%16==0:
                                progress_file.write_text(json.dumps(progress))
                        progress_file.write_text(json.dumps(progress))
            if temporary.stat().st_size !=size: raise ValueError("Incomplete file")
            temporary.replace(path)
        if path.stat().st_size !=size: raise ValueError("File size mismatch")
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle,"sha256").hexdigest()
        if expected and digest != expected: raise ValueError("Checkpoint SHA-256 mismatch")
        receipts.append({"file":name,"url":url,"bytes":size,"sha256":digest})
    inventory = {"model":MODEL,"revision":REVISION,"license":"MIT","files":receipts,
                 "downloaded_bytes_total":progress["downloaded_bytes"]}
    (HERE/"turbo_inventory.json").write_text(json.dumps(inventory,indent=2)+"\n")
    print(json.dumps({"model":MODEL,"downloaded_bytes_total":progress["downloaded_bytes"],"verified_files":len(receipts)}))
