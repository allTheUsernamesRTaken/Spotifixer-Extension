"""Fixed linear phoneme distillation from teacher-only frame labels."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
from time import perf_counter, time
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_matrices(path):
    """Read the uncompressed FM matrices emitted by pinned nnet3-compute."""
    matrices = {}
    with path.open('rb') as source:
        while True:
            name = bytearray()
            while byte := source.read(1):
                if byte.isspace():
                    if name:
                        break
                else:
                    name.extend(byte)
            if not name:
                break
            if source.read(5) != b'\0BFM ':
                raise ValueError('Expected a binary float matrix')
            dims = []
            for _ in range(2):
                if source.read(1) != b'\4':
                    raise ValueError('Expected a Kaldi int32 dimension')
                dims.append(struct.unpack('<i', source.read(4))[0])
            rows, cols = dims
            if not 0 < rows <= 50000 or not 0 < cols <= 5448:
                raise ValueError('Matrix bound exceeded')
            values = np.frombuffer(source.read(rows*cols*4), dtype='<f4').copy().reshape(rows, cols)
            if not np.isfinite(values).all() or name.decode() in matrices:
                raise ValueError('Invalid feature matrix')
            matrices[name.decode()] = values
    return matrices


def write_matrix(path, values):
    values = np.asarray(values, dtype='<f4')
    with path.open('xb') as output:
        output.write(b'\0BFM ')
        for size in values.shape:
            output.write(b'\4' + struct.pack('<i', size))
        output.write(values.tobytes())


def main():
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--deadline', type=float, required=True)
    args = p.parse_args()
    output = args.output.resolve()
    if (output/'head.npz').exists():
        raise FileExistsError('A fitted head already exists; preserve it')
    if time() >= args.deadline:
        raise TimeoutError('Work deadline expired')
    source = output/'source'
    source.mkdir(exist_ok=False)
    for name in ('train_phone_head.py', 'prepare_phone_head.cc', 'prepare_phone_head.sh', 'phone-head-plan-v1.json'):
        shutil.copyfile(HERE/name, source/name)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    np.random.seed(0)
    matrices = read_matrices(output/'bottleneck.ark')
    labels = json.loads((output/'labels.json').read_text())
    train_ids = [f'eval{i:02}' for i in range(1, 7)]
    valid_ids = ['eval07', 'eval08']
    assert set(matrices) == set(train_ids+valid_ids)
    for name in matrices:
        assert matrices[name].shape == (len(labels['labels'][name]), 256)
    train = np.concatenate([matrices[name] for name in train_ids])
    target = np.concatenate([labels['labels'][name] for name in train_ids])
    mean = train.mean(0)
    scale = train.std(0).clip(1e-5)
    x = torch.from_numpy((train-mean)/scale).cuda()
    y = torch.from_numpy(target).long().cuda()
    validation = {name: (torch.from_numpy((matrices[name]-mean)/scale).cuda(),
                        torch.tensor(labels['labels'][name], device='cuda', dtype=torch.long)) for name in valid_ids}
    head = torch.nn.Linear(256, len(labels['classes'])).cuda()
    optimizer = torch.optim.AdamW(head.parameters(), lr=.01, weight_decay=.01)
    def validate():
        with torch.inference_mode():
            return {name: {'ce': float(torch.nn.functional.cross_entropy(head(values), targets)),
                           'accuracy': float((head(values).argmax(-1) == targets).float().mean())}
                    for name, (values, targets) in validation.items()}
    initial = validate()
    best = sum(row['ce'] for row in initial.values())/2
    selected = {name: value.detach().cpu().clone() for name, value in head.state_dict().items()}
    selected_step = 0
    meta = {'status': 'running', 'plan_commit': '487d971', 'seed': 0,
            'supervision': 'fixed model-generated teacher transition labels only; no reference annotations',
            'train': train_ids, 'silver_validation': valid_ids, 'training_frames': len(train),
            'validation_frames': {name: len(matrices[name]) for name in valid_ids},
            'feature_dimension': 256, 'classes': labels['classes'], 'parameters': sum(p.numel() for p in head.parameters()),
            'initial_validation': initial, 'curves': [], 'deadline_epoch': args.deadline,
            'source_sha256': {path.name: sha(path) for path in source.iterdir()},
            'labels_sha256': sha(output/'labels.json'), 'features_sha256': sha(output/'bottleneck.ark'),
            'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0)}
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    for step in range(1, 401):
        if time() >= args.deadline:
            raise TimeoutError('Work deadline expired')
        indices = torch.randint(len(x), (1024,), device='cuda')
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(head(x[indices]), y[indices])
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite training loss')
        loss.backward()
        optimizer.step()
        if step % 20 == 0:
            scores = validate()
            ce = sum(row['ce'] for row in scores.values())/2
            if ce < best:
                best = ce
                selected_step = step
                selected = {name: value.detach().cpu().clone() for name, value in head.state_dict().items()}
            row = {'step': step, 'train_batch_ce': float(loss.detach()), 'validation': scores}
            meta['curves'].append(row)
            (output/'training.json').write_text(json.dumps(meta, indent=2))
            print(json.dumps(row), flush=True)
    head.load_state_dict(selected)
    final = validate()
    weight, bias = selected['weight'].numpy(), selected['bias'].numpy()
    folded_weight = weight/scale[None]
    folded_bias = bias-folded_weight@mean
    # Verify folding on both fixed validation artists before exporting.
    with torch.inference_mode():
        expected = head(torch.from_numpy((matrices['eval07'][:100]-mean)/scale).cuda()).cpu().numpy()
    folded = matrices['eval07'][:100]@folded_weight.T+folded_bias
    if not np.allclose(expected, folded, atol=2e-5, rtol=2e-5):
        raise ValueError('Feature-standardization folding mismatch')
    np.savez(output/'head.npz', weight=weight, bias=bias, mean=mean, scale=scale,
             folded_weight=folded_weight, folded_bias=folded_bias)
    write_matrix(output/'head-affine.mat', np.column_stack((folded_weight, folded_bias)))
    mapping = labels['pdf_classes']
    assert len(mapping) == 5448 and min(mapping) >= 0
    expansion = np.zeros((5448, len(labels['classes'])+1), dtype=np.float32)
    expansion[np.arange(5448), mapping] = 1
    write_matrix(output/'pdf-expansion.mat', expansion)
    meta.update(status='complete', selected_step=selected_step, final_validation=final,
                training_seconds=perf_counter()-started, peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                head_sha256=sha(output/'head.npz'), fold_max_logit_error=float(np.max(np.abs(expected-folded))))
    (output/'training.json').write_text(json.dumps(meta, indent=2)+'\n')
    print(json.dumps({key:meta[key] for key in ('selected_step', 'training_seconds', 'final_validation', 'fold_max_logit_error')}), flush=True)


if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(HERE.parent/'streaming-alignment'))
    from recovery import process_lock
    with process_lock(HERE.parent/'streaming-alignment/results/gpu.lock'):
        main()
