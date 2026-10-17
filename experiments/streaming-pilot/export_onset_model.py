"""Inference/next-stage export of unchanged own onset-model weights and lineage."""
import argparse
import json
from pathlib import Path
import torch
from data import HERE,atomic_json,sha256
from phone_onset_model import PhoneOnsetAcoustic


def export(checkpoint,output):
    if output.exists() or output.with_suffix('.json').exists():raise FileExistsError('Preserve frozen onset export')
    runpath=checkpoint.parent/'run.json'
    if runpath.exists() and json.loads(runpath.read_text())['status'] not in ('complete','checkpointed_budget_stop'):
        raise ValueError('Export requires frozen/stopped source')
    digest=sha256(checkpoint);state=torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True);contract=state['contract']
    if contract['architecture']!='mel_phone_frame_onset_events':raise ValueError('Expected actual onset model')
    for name,value in contract['sources'].items():
        if sha256(HERE/name)!=value:raise ValueError('Onset model/training source changed: '+name)
    model=PhoneOnsetAcoustic(contract['seed']);model.load_state_dict(state['model'],strict=True);del model
    output.parent.mkdir(parents=True,exist_ok=True);temporary=output.with_suffix('.tmp')
    if temporary.exists():raise FileExistsError('Preserve unfinished onset export')
    torch.save({'model':state['model'],'step':state['step'],'contract':contract,'source_checkpoint_sha256':digest},temporary)
    if sha256(checkpoint)!=digest:raise ValueError('Source changed during frozen export')
    temporary.replace(output)
    copied=torch.load(output,map_location='cpu',weights_only=False,mmap=True)
    if copied['contract']!=contract or not all(torch.equal(value,copied['model'][key]) for key,value in state['model'].items()):raise ValueError('Export changed model tensors')
    receipt={'source':str(checkpoint.resolve()),'source_checkpoint_sha256':digest,'step':state['step'],
        'output_sha256':sha256(output),'output_bytes':output.stat().st_size,'all_model_tensors_bit_exact':True,
        'operation':'remove optimizer/RNG payload only; retain all dense/onset/voice weights and full lineage contract; original resumable source retained',
        'source_sha256':sha256(Path(__file__))}
    atomic_json(output.with_suffix('.json'),receipt);return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();print(json.dumps(export(args.checkpoint,args.output)),flush=True)
