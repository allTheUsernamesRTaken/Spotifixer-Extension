"""Acquire the official streaming encoder assets for a secondary control.

No model execution, training or audio upload. Files stay in ignored .models.
This does not replace the primary scratch fit or claim singing accuracy.
"""
import argparse
import json
from pathlib import Path
import shutil
from time import time
from urllib.request import Request,urlopen
from data import HERE,atomic_json,sha256
from recovery import utc_now

ASSETS={'emformer_rnnt_base_librispeech.pt':'models/emformer_rnnt_base_librispeech.pt',
        'global_stats_rnnt_librispeech.json':'pipeline-assets/global_stats_rnnt_librispeech.json'}


def acquire(output,deadline):
    output.mkdir(parents=True,exist_ok=True)
    if (output/'receipt.json').exists():
        receipt=json.loads((output/'receipt.json').read_text())
        for entry in receipt['assets']:
            if sha256(output/entry['file'])!=entry['sha256']:raise ValueError('Asset changed')
        print('Existing assets verified');return
    assets=[]
    for name,relative in ASSETS.items():
        destination=output/name
        if destination.exists():raise FileExistsError('Preserve unreceipted asset; inspect before reusing')
        temporary=output/(name+'.part')
        if temporary.exists():raise FileExistsError('Preserve interrupted partial download')
        url='https://download.pytorch.org/torchaudio/'+relative
        with urlopen(Request(url,headers={'User-Agent':'Spotifixer-local-research/1.0'}),timeout=30) as response,temporary.open('xb') as handle:
            declared=int(response.headers['Content-Length'])
            if not 0<declared<600*1024**2 or shutil.disk_usage(output).free<declared+6*1024**3:
                raise ValueError('Unexpected size or inadequate free storage')
            received=0
            while True:
                if time()>=deadline:raise TimeoutError('Work-period deadline')
                block=response.read(1024**2)
                if not block:break
                received+=len(block)
                if received>declared:raise ValueError('Exceeded declared size')
                handle.write(block)
            if received!=declared:raise ValueError('Truncated download')
            etag=response.headers.get('ETag')
        temporary.replace(destination)
        assets.append({'file':name,'url':url,'bytes':received,'etag':etag,'sha256':sha256(destination)})
    receipt={'schema':1,'status':'complete','recorded_at':utc_now(),'source_sha256':sha256(Path(__file__)),
             'assets':assets,'purpose':'secondary pretrained streaming-encoder CTC comparison; not teacher labels or the primary scratch model',
             'provenance':'official torchaudio LibriSpeech Emformer RNN-T bundle; retain encoder, replace RNN-T predictor/joiner with fresh character CTC/activity heads',
             'source':'https://docs.pytorch.org/audio/2.8/tutorials/online_asr_tutorial.html',
             'recipe':'https://github.com/pytorch/audio/tree/v2.8.0/examples/asr/emformer_rnnt',
             'terms':'PyTorch Audio code BSD-2-Clause; LibriSpeech source audio CC BY4.0. Model download has no separate per-file license statement; do not infer an open redistribution grant.',
             'limits':'Speech initialization, not singing quality evidence. Changed architecture/size/context versus custom scratch; CNN-only matched control remains separate. No public rollout/upload.',
             'gpu_job_started':False,'paid_compute_used':False,'test_data_read':False}
    atomic_json(output/'receipt.json',receipt)
    print(json.dumps({'status':'complete','bytes':sum(r['bytes'] for r in assets)}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'.models/emformer-v1')
    parser.add_argument('--deadline',type=float,required=True)
    args=parser.parse_args();acquire(args.output,args.deadline)
