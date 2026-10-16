"""Export fitted head to local Kaldi and independently verify frame outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
from train_phone_head import read_matrices

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def linux(path):
    value = path.resolve().as_posix()
    return '/mnt/' + value[0].lower() + value[2:]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    output = args.output.resolve()
    training = json.loads((output/'training.json').read_text())
    assert training['status'] == 'complete' and training['head_sha256'] == sha(output/'head.npz')
    vendor = ROOT/'experiments/lyrics-alignment/.tools/vendor/NUSAutoLyrixAlign'
    original = vendor/'exp_asru_PHON/chain/cnn-tdnn_sp/final.mdl'
    config = '\n'.join([
        f'component name=spotifixer.phone-affine type=FixedAffineComponent matrix={linux(output/"head-affine.mat")}',
        'component-node name=spotifixer.phone-affine component=spotifixer.phone-affine input=output.linear',
        'component name=spotifixer.phone-prob type=LogSoftmaxComponent dim=40',
        'component-node name=spotifixer.phone-prob component=spotifixer.phone-prob input=spotifixer.phone-affine',
        f'component name=spotifixer.pdf-expand type=FixedAffineComponent matrix={linux(output/"pdf-expansion.mat")}',
        'component-node name=spotifixer.pdf-expand component=spotifixer.pdf-expand input=spotifixer.phone-prob',
        'output-node name=output input=spotifixer.pdf-expand', ''])
    (output/'export.config').write_text(config)
    (output/'edits.config').write_text('remove-output-nodes name=output-xent\nremove-orphans\n')
    base = ['wsl', '-d', 'Ubuntu-24.04', '--', 'timeout', '90', 'singularity', 'exec', '--bind', '/mnt/c:/mnt/c', linux(vendor/'kaldi.simg')]
    commands = [
        [linux(HERE/'.build/phone-probe-v1'), 'ark:'+linux(output/'input-features.ark'), 'ark:'+linux(output/'probe-features.ark')],
        ['/kaldi_env/kaldi/src/nnet3bin/nnet3-am-copy', '--nnet-config='+linux(output/'export.config'),
         '--edits-config='+linux(output/'edits.config'), linux(original), linux(output/'final.mdl')],
        ['/kaldi_env/kaldi/src/nnet3bin/nnet3-am-copy', '--raw=true', linux(output/'final.mdl'), linux(output/'final.raw')],
        ['/kaldi_env/kaldi/src/nnet3bin/nnet3-compute', '--use-gpu=no', '--frame-subsampling-factor=3', '--frames-per-chunk=60',
         linux(output/'final.raw'), 'ark:'+linux(output/'probe-features.ark'), 'ark:'+linux(output/'probe-logits.ark')],
    ]
    for name in ('final.mdl', 'final.raw', 'probe-logits.ark'):
        if (output/name).exists():
            raise FileExistsError('Preserve existing export: '+name)
    with (output/'export.log').open('w') as log:
        for command in commands:
            subprocess.run(base+command, stdout=log, stderr=subprocess.STDOUT, check=True)
    features = read_matrices(output/'bottleneck.ark')['eval07'][:100]
    head = np.load(output/'head.npz')
    phone = features@head['folded_weight'].T+head['folded_bias']
    phone -= phone.max(1, keepdims=True)
    phone -= np.log(np.exp(phone).sum(1, keepdims=True))
    mapping = json.loads((output/'labels.json').read_text())['pdf_classes']
    expected = phone[:, mapping]
    actual = read_matrices(output/'probe-logits.ark')['probe'][:100]
    error = float(np.max(np.abs(actual-expected)))
    if not np.allclose(expected, actual, atol=3e-4, rtol=1e-5):
        raise ValueError(f'Exported CPU output mismatch: {error}')
    receipt = {'passed': True, 'mode': '100 fixed validation frames, all5448outputs; exported full CPU model versus PyTorch-trained folded affine/logsoftmax',
               'max_log_probability_error': error, 'model_sha256': sha(output/'final.mdl'),
               'original_model_sha256': sha(original), 'source_sha256': sha(Path(__file__)),
               'head_sha256': sha(output/'head.npz'), 'reference_annotations_read': False}
    (output/'export.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
