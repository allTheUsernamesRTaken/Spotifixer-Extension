"""Read-only current-file inventory; never estimates outputs from disk-free delta."""
import argparse
from collections import defaultdict
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
from prepare_muljam import ROOT,atomic_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--since',type=float,default=datetime(2026,10,15,9,42,49,tzinfo=timezone.utc).timestamp())
    args=parser.parse_args()
    if args.output.exists(): raise FileExistsError('Preserve prior inventory')
    groups=defaultdict(int); counts=defaultdict(int)
    for current,dirs,files in os.walk(ROOT):
        dirs[:]=[d for d in dirs if d not in ('.git','node_modules','.venv')]
        for name in files:
            path=Path(current)/name; stat=path.stat()
            if stat.st_ctime<args.since: continue
            parts=path.relative_to(ROOT).parts
            group=str(Path(*parts[:2])) if parts[0]=='experiments' else parts[0]
            groups[group]+=stat.st_size; counts[group]+=1
    result={'created_utc':datetime.now(timezone.utc).isoformat(),'since_epoch':args.since,
        'new_current_bytes':sum(groups.values()),'groups':dict(groups),'files':dict(counts),
        'free_disk_bytes':shutil.disk_usage(ROOT).free,
        'method':'Windows creation time since Goal launch, currentfiles excluding git venv node_modules; includes downloads; excludes deletedtemps and overwrittenoldfiles. Snapshot may include active files at their observed size.'}
    atomic_json(args.output,result); print(json.dumps(result),flush=True)


if __name__=='__main__': main()
