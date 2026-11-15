from pathlib import Path

import pytest
import torch
import torchaudio

from ml.model import AcousticModel, SpeechFeatures, ctc_losses


@pytest.fixture(scope="module")
def model():
    torch.set_num_threads(4)
    assets = Path("artifacts/models/emformer")
    if not (assets / "global_stats_rnnt_librispeech.json").exists():
        pytest.skip("Prepared official normalization statistics required")
    return AcousticModel(dict(initialization="scratch", assets=str(assets), dropout=0., specaugment={}), 5).eval()


def test_frontend_matches_official_features_and_arbitrary_received_packets(model):
    pcm = torch.randn(1, 16000)*.1
    actual = model.features(pcm)
    power = torchaudio.transforms.MelSpectrogram(sample_rate=16000, n_fft=400, n_mels=80, hop_length=160)(pcm).transpose(1, 2) * 32767.**2
    expected = (torch.where(power > torch.e, power.clamp_min(torch.e).log(), power/torch.e)-model.features.mean)*model.features.invstddev
    torch.testing.assert_close(actual, expected[:, :actual.shape[1]], atol=2e-5, rtol=2e-5)
    outputs, tail, started, left = [], None, False, 0
    for width in [1, 198, 1, 1, 17, 320, 777, 3840, 10845]:
        piece = pcm[:, left:left+width]
        if not piece.numel():
            break
        values, tail, started = model.features.chunk(piece, tail, started)
        outputs.append(values)
        left += piece.shape[1]
        assert tail.shape[-1] <= 399
    torch.testing.assert_close(torch.cat(outputs, 1), actual, atol=2e-5, rtol=2e-5)


@torch.inference_mode()
def test_padding_does_not_change_short_example_outputs(model):
    short = torch.randn(1, (32+4-1)*160+200)*.1
    long = torch.randn(1, (64+4-1)*160+200)*.1
    single = model(short, torch.tensor([32]))
    padded = torch.nn.functional.pad(short, (0, long.shape[-1]-short.shape[-1]))
    batch = model(torch.cat((padded, long)), torch.tensor([32, 64]))
    torch.testing.assert_close(batch[0, :8], single[0], atol=3e-5, rtol=3e-5)


def test_streaming_blocks_match_parallel_and_exclude_future(model):
    features = torch.randn(1, 16*5+4, 80)
    with torch.inference_mode():
        parallel, _ = model.encoder(features, torch.tensor([80]))
        changed = features.clone()
        changed[:, 20:] = torch.randn_like(changed[:, 20:])
        other, _ = model.encoder(changed, torch.tensor([80]))
        torch.testing.assert_close(parallel[:, :4], other[:, :4], atol=3e-5, rtol=3e-5)
        outputs, state = [], None
        for left in range(0, 80, 16):
            logits, state = model.encode_block(features[:, left:left+20], state)
            outputs.append(logits)
        torch.testing.assert_close(torch.cat(outputs, 1), model.ctc(parallel), atol=3e-5, rtol=3e-5)
    model.train()
    model.zero_grad()
    output, _ = model.encode_block(features[:, :20])
    output.square().mean().backward()
    assert model.encoder.input_linear.weight.grad is not None
    assert torch.isfinite(model.encoder.input_linear.weight.grad).all()
    model.zero_grad()
    model.eval()


def test_batched_ctc_matches_unpadded_objectives_and_gradients():
    logits = torch.randn(2, 9, 29, requires_grad=True)
    batch = dict(targets=torch.tensor([2, 2, 4, 5, 6]), lengths=torch.tensor([9, 6]),
                 target_lengths=torch.tensor([3, 2]))
    losses = ctc_losses(logits, batch)
    for i, (target, length) in enumerate(((batch["targets"][:3], 9), (batch["targets"][3:], 6))):
        single = dict(targets=target, lengths=torch.tensor([length]), target_lengths=torch.tensor([len(target)]))
        torch.testing.assert_close(losses[i], ctc_losses(logits[i:i+1, :length], single)[0])
    losses.mean().backward()
    assert logits.grad[1, 6:].abs().sum() == 0
