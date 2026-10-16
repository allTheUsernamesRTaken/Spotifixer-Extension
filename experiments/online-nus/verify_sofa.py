"""Safe checkpoint/source contract on a saved16k tab-capture prefix, no lyrics."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter,time
import numpy as np
import soundfile as sf
import torch
from torch import nn
from scipy.signal import resample_poly
from prepare_muljam import HERE,ROOT,atomic_json,sha256
from fetch_sofa import EXPECTED,SIZE
sys.path.insert(0,str(HERE.parent/'streaming-alignment'))
from recovery import process_lock


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deadline',type=float,required=True)
    parser.add_argument('--output',type=Path,default=HERE/'results/sofa-contract-v2')
    parser.add_argument('--full-precision',action='store_true')
    args=parser.parse_args()
    output=args.output.resolve(); output.mkdir(parents=True,exist_ok=False)
    (output/'source.py').write_bytes(Path(__file__).read_bytes())
    if args.full_precision:
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.set_float32_matmul_precision('highest')
    precision={'matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,
               'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32,
               'float32_matmul_precision':torch.get_float32_matmul_precision()}
    asset=HERE/'results/sofa-assets-v1/combined.ckpt'
    inventory=HERE/'results/sofa-inventory-v1'; source=inventory/'source'
    pinned=json.loads((inventory/'receipt.json').read_text())
    if asset.stat().st_size!=SIZE or sha256(asset)!=EXPECTED: raise ValueError('Exact pinned checkpoint required')
    for name,checksum in pinned['source_files_sha256'].items():
        if sha256(source/name)!=checksum: raise ValueError('Pinned upstream source changed')
    unsafe=torch.serialization.get_unsafe_globals_in_checkpoint(asset)
    if unsafe: raise ValueError(f'No automatic unsafe pickle fallback: {unsafe}')
    torch.set_num_threads(4); started=perf_counter()
    checkpoint=torch.load(asset,map_location='cpu',weights_only=True,mmap=True)
    params=checkpoint['hyper_parameters']; state=checkpoint['state_dict']
    sys.path.insert(0,str(source))
    # These exact pinned public modules were inspected before import. No
    # Trainer/logger/optimizer/download routines are invoked.
    from modules.task.forced_alignment import LitForcedAlignmentTask
    from modules.layer.backbone.unet import UNetBackbone
    from modules.layer.block.resnet_block import ResidualBasicBlock
    from modules.layer.scaling.stride_conv import DownSampling,UpSampling
    from modules.rmvpe.spec import MelSpectrogram
    original=LitForcedAlignmentTask(**params).eval()
    original.load_state_dict(state,strict=True)
    config=params['model_config']; mel=params['melspec_config']
    class Inference(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone=UNetBackbone(mel['n_mels'],config['hidden_dims'],config['hidden_dims'],
                ResidualBasicBlock,DownSampling,UpSampling,down_sampling_factor=config['down_sampling_factor'],
                down_sampling_times=config['down_sampling_times'],channels_scaleup_factor=config['channels_scaleup_factor'])
            self.head=nn.Linear(config['hidden_dims'],42)
        def forward(self,values):
            logits=self.head(self.backbone(values))
            return logits[:,:,2:],logits[:,:,0],torch.cat([logits[:,:,[1]],logits[:,:,3:]],dim=-1)
    inference=Inference().eval()
    inference_state={k:v for k,v in state.items() if k.startswith(('backbone.','head.'))}
    inference.load_state_dict(inference_state,strict=True)
    fixture=ROOT/'local_sync/.state/qa-1792124703184/jobs/645a5ebc4ba3c76e89c2290f/audio.wav'
    pcm,rate=sf.read(fixture,frames=16000*6,dtype='float32')
    if rate!=16000 or pcm.ndim!=1: raise ValueError('Actual16kmono capture fixture required')
    # Only the received six-second prefix enters native44.1k preprocessing.
    received=resample_poly(pcm,441,160).astype(np.float32)
    extractor=MelSpectrogram(mel['n_mels'],mel['sample_rate'],mel['win_length'],mel['hop_length'],
        mel['n_fft'],mel['fmin'],mel['fmax'],mel['clamp'])
    features=extractor(torch.from_numpy(received)[None])
    features=(features-features.mean())/features.std()
    features=features.repeat_interleave(mel['scale_factor'],dim=-1).transpose(1,2)
    if time()>=args.deadline: raise TimeoutError('Contract deadline')
    with torch.inference_mode():
        tick=perf_counter(); expected=original(features); original_seconds=perf_counter()-tick
        tick=perf_counter(); actual=inference(features); cpu_seconds=perf_counter()-tick
        wrapper_error=max(float((a-b).abs().max()) for a,b in zip(expected,actual))
        if wrapper_error!=0: raise ValueError('Minimal inference differs from exact original source')
        del original
        gpu=inference.cuda(); values=features.cuda()
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); tick=perf_counter()
        on_gpu=gpu(values); torch.cuda.synchronize(); gpu_seconds=perf_counter()-tick
        gpu_error=max(float((a.cpu()-b).abs().max()) for a,b in zip(on_gpu,actual))
        branch_errors=[float((a.cpu()-b).abs().max()) for a,b in zip(on_gpu,actual)]
    receipt={'passed':gpu_error<=1e-3,'precision':precision,'branch_cpu_gpu_max_logit_errors':branch_errors,
             'mode':'Actual saved16k tabcapture six-second prefix, received-only upsampling; source/inference contract only, not accuracy or live streaming',
             'checkpoint_sha256':EXPECTED,'code_revision':pinned['code_revision'],'inventory_receipt_sha256':sha256(inventory/'receipt.json'),
             'unsafe_pickle_globals':unsafe,'strict_original_state_load':True,'strict_inference_state_load':True,
             'inference_parameters':sum(v.numel() for v in inference_state.values()),'original_wrapper_max_logit_error':wrapper_error,
             'cpu_gpu_max_logit_error':gpu_error,'original_cpu_seconds':original_seconds,'inference_cpu_seconds':cpu_seconds,
             'gpu_first_forward_seconds':gpu_seconds,'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated(),
             'output_shapes':[list(v.shape) for v in actual],'model_config':config,'mel_config':mel,
             'fixture_sha256':sha256(fixture),'source_sha256':sha256(__file__),'elapsed_seconds':perf_counter()-started,
             'limits':'GroupNorm and symmetric context use the entire supplied window. Actual stream adapter/future invariance/availability/scoring remain required.'}
    atomic_json(output/'receipt.json',receipt); print(json.dumps(receipt),flush=True)
    if not receipt['passed']: raise ValueError('Selected-source CPU/GPU tolerance failed; measurements preserved')


if __name__=='__main__':
    with process_lock(HERE.parent/'streaming-alignment/results/gpu.lock'): main()
