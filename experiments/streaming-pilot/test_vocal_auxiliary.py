"""Inference identity, source clocks and causality of original-vocal targets."""
import tempfile
from pathlib import Path
import unittest
import wave
import numpy as np
import torch
from phone_onset_model import PhoneOnsetAcoustic
from vocal_auxiliary import VocalAuxiliary, supervised_vocals, source_spectrum, read_original_vocal
from model import STRIDE, RECEPTIVE


class VocalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(2)

    def test_parent_identity_and_packet_prefixes(self):
        parent = PhoneOnsetAcoustic().eval()
        model = VocalAuxiliary().eval(); model.initialize_onset_parent(parent.state_dict())
        torch.manual_seed(55); pcm = torch.randn(1, 32000) * .02
        with torch.no_grad():
            a = parent.forward_onset_chunk(pcm); b = model.forward_vocal_chunk(pcm)
            for x, y in zip(a[:3], b[:3]): torch.testing.assert_close(x, y, atol=0, rtol=0)
            state = None; pieces = [[], [], [], []]
            for left in range(0, pcm.shape[-1], 173):
                result = model.forward_vocal_chunk(pcm[:, left:left + 173], state)
                state = result[-1]
                for target, part in zip(pieces, result[:4]): target.append(part)
            for actual, expected in zip(pieces, b[:4]):
                torch.testing.assert_close(torch.cat(actual, 1), expected, atol=3e-6, rtol=3e-5)

    def test_target_clock_and_no_future_transform(self):
        model = VocalAuxiliary().eval()
        torch.manual_seed(18); pcm = torch.randn(1, 48000) * .03
        first = 60; left = first * STRIDE
        with torch.no_grad():
            crop = pcm[:, left:left + 16000]
            result = supervised_vocals(model, crop, pcm[:, :left])
            target = source_spectrum(model, crop)
            self.assertEqual(result[-1].shape, target.shape)
            self.assertEqual(target.shape[1], (16000 - RECEPTIVE) // STRIDE + 1)
            all_targets = source_spectrum(model, pcm)
            # GEMM tiling can differ with frame-batch length; this tolerance is
            # far below a frame shift and does not permit a changed sample clock.
            torch.testing.assert_close(target, all_targets[:, first:first + len(target[0])], atol=1e-6, rtol=3e-5)
            altered = pcm.clone(); altered[:, 16000:] = 0
            end = (16000 - RECEPTIVE) // STRIDE + 1
            torch.testing.assert_close(source_spectrum(model, altered)[:, :end], all_targets[:, :end], atol=0, rtol=0)
            self.assertFalse(target.requires_grad)

    def test_reject_mismatched_source_clock(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'vocal.wav'
            with wave.open(str(path), 'wb') as handle:
                handle.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                handle.writeframes(np.zeros(1000, dtype='<i2').tobytes())
            self.assertEqual(len(read_original_vocal(path, 1000)), 1000)
            with self.assertRaises(ValueError): read_original_vocal(path, 1001)


if __name__ == '__main__': unittest.main()
