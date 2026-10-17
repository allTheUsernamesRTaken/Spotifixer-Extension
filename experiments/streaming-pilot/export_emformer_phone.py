"""Freeze an inference-only copy without duplicating optimizer moments.

Require a frozen/stopped input. Memory-map its tensors so optimizer moments are
not materialized just to discard them. Full training files stay intact.
"""
import argparse
import json
from pathlib import Path
import torch
from data import HERE,atomic_json,sha256
from emformer_phone import EmformerPhoneAcoustic


def export(checkpoint,output):
    if output.exists() or output.with_suffix('.json').exists():raise FileExistsError('Preserve frozen export')
    runpath=checkpoint.parent/'run.json'
    if runpath.exists() and json.loads(runpath.read_text())['status'] not in ('complete','checkpointed_budget_stop'):
        raise ValueError('Export requires a frozen or stopped checkpoint')
    source_hash=sha256(checkpoint)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True)
    contract=state['contract']
    if contract['architecture']!='emformer_dense_phone':raise ValueError('Expected native phone model')
    for name,digest in contract['sources'].items():
        if sha256(HERE/name)!=digest:raise ValueError('Acoustic training source changed: '+name)
    model=EmformerPhoneAcoustic(initialization='scratch');model.load_state_dict(state['model'],strict=True);del model
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary=output.with_suffix('.tmp')
    if temporary.exists():raise FileExistsError('Preserve unfinished export')
    torch.save({'model':state['model'],'step':state['step'],'contract':contract,
        'source_checkpoint_sha256':source_hash,'operation':'remove optimizer/RNG only; every model tensor unchanged'},temporary)
    if sha256(checkpoint)!=source_hash:raise ValueError('Checkpoint changed during frozen export')
    temporary.replace(output)
    receipt={'source':str(checkpoint.resolve()),'source_checkpoint_sha256':source_hash,'source_step':state['step'],
        'output_sha256':sha256(output),'output_bytes':output.stat().st_size,
        'operation':'inference-only export, unchanged model tensors and full training contract; source resumable state retained',
        'source_sha256':sha256(Path(__file__))}
    atomic_json(output.with_suffix('.json'),receipt);return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(export(args.checkpoint,args.output)),flush=True)
