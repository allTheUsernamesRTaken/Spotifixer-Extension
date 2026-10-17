"""Export unchanged dense outputs for the existing received-phone runtime.

The separate sequence projections are removed. Preserve the whole training contract
and checkpoint hash so this export cannot be mistaken for the original CE fit.
"""
import argparse
import json
from pathlib import Path
import shutil
import torch
from data import HERE,atomic_json,sha256
from phone_model import PhoneAcoustic


def dense_checkpoint(state,parent_hash):
    contract=state['contract']
    if contract['architecture'] not in ('mel_phone_frame_ce_sequence','mel_phone_frame_ce_independent_sequence'):raise ValueError('Expected own dual-objective phone checkpoint')
    weights={name:value for name,value in state['model'].items() if not name.startswith(('sequence_blank.','sequence_sounds.'))}
    # Strict load proves only the sequence projections were removed; no acoustic
    # reinitialization, extra normalization, output remapping or score tuning.
    PhoneAcoustic().load_state_dict(weights,strict=True)
    base=contract['parent_contract']
    return {'model':weights,'step':state['step'],'contract':{**base,
        'training_stage':'continued own scratch dense-phone model with joint sequence supervision',
        'sequence_supervision':contract.get('sequence_labels','see original adaptation contract'),
        'adaptation_contract':contract,'adaptation_checkpoint_sha256':parent_hash,
        'dense_runtime_semantics':'same40dense outputs, silence0; separate CTC projections removed; CE calibration after joint loss not guaranteed'}}


def export(checkpoint,output):
    if output.exists():raise FileExistsError('Frozen exports cannot be overwritten')
    output.parent.mkdir(parents=True,exist_ok=True)
    snapshot=output.with_suffix('.source.pt')
    if snapshot.exists():raise FileExistsError('Preserve existing source snapshot')
    # Training may atomically replace latest.pt. Read/hash a frozen copy so
    # the export can never receive the next checkpoint's provenance by mistake.
    shutil.copyfile(checkpoint,snapshot)
    state=torch.load(snapshot,map_location='cpu',weights_only=False)
    for name,digest in state['contract']['sources'].items():
        if sha256(HERE/name)!=digest:raise ValueError('Adaptation source differs: '+name)
    result=dense_checkpoint(state,sha256(snapshot))
    torch.save(result,output)
    receipt={'source':str(checkpoint.resolve()),'source_snapshot':str(snapshot.resolve()),'source_sha256':sha256(snapshot),'export_sha256':sha256(output),
        'step':state['step'],'operation':'Remove separate CTC projections only; preserve all dense model tensors bit-for-bit',
        'limitation':result['contract']['dense_runtime_semantics']}
    atomic_json(output.with_suffix('.json'),receipt);return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    print(json.dumps(export(args.checkpoint,args.output)),flush=True)
