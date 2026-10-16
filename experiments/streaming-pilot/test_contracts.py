"""Independent stream, supervision and split contracts; no test corpus access."""
import unittest
from unittest.mock import patch
import numpy as np
import torch
from model import Acoustic, ReceivedStream, PACKET, LABELS, WINDOW, lengths


class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.model = Acoustic('scratch').eval()

    def test_scratch_never_loads_pretrained_weights(self):
        import torchaudio
        with patch.object(torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H,'get_model',side_effect=AssertionError('Pretrained load in scratch path')):
            with patch('torch.load',side_effect=AssertionError('Checkpoint load in scratch path')):
                fresh=Acoustic('scratch',seed=19)
        self.assertTrue(all(parameter.requires_grad for parameter in fresh.parameters()))
        # Normalization scales/biases legitimately start at one/zero. Compare a
        # learned convolution kernel, whose fresh values must depend on the seed.
        kernel=lambda module:next(p for p in module.parameters() if p.ndim==3)
        self.assertFalse(torch.equal(kernel(fresh.features),kernel(self.model.features)))

    def test_exact_lengths_and_gradients(self):
        model = self.model.train()
        pcm = torch.randn(1, 17321)
        ctc, voice = model(pcm)
        # Derive length by each physical convolution, independently of helper.
        size = pcm.shape[1]
        for kernel, stride in [(10,5),(3,2),(3,2),(3,2),(3,2),(2,2),(2,2)]:
            size = (size-kernel)//stride+1
        self.assertEqual(ctc.shape, (1, size, len(LABELS)))
        self.assertEqual(voice.shape, (1, size))
        self.assertEqual(int(lengths(torch.tensor([17321]))[0]), size)
        (ctc.square().mean()+voice.square().mean()).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        model.zero_grad(); model.eval()

    def test_received_prefix_and_direct_window_parity(self):
        rng = np.random.default_rng(7)
        audio = rng.uniform(-.3, .3, PACKET*40).astype(np.float32)
        changed = audio.copy(); changed[PACKET*34:] *= -1
        first, second = ReceivedStream(self.model), ReceivedStream(self.model)
        times, different = [], False
        for index in range(40):
            output = first.accept(audio[index*PACKET:(index+1)*PACKET])
            other = second.accept(changed[index*PACKET:(index+1)*PACKET])
            if index < 34:
                for a, b in zip(output, other):
                    self.assertTrue(torch.equal(a,b))
            elif len(output[0]) and not torch.equal(output[0], other[0]):
                different = True
            self.assertLessEqual(len(first.buffer), WINDOW)
            times.extend(output[2].tolist())
            if len(output[2]):
                self.assertLessEqual(float(output[2][-1])+.0125+.24, (index+1)*.24+1e-9)
            if index == 38:
                # Independently run exact globally phased PCM slice.
                end = (index+1)*PACKET
                start = max(0,end-WINDOW)//320*320
                with torch.inference_mode():
                    logits, voice = self.model(torch.from_numpy(audio[start:end])[None])
                ids = torch.round((output[2]*16000-200)/320).long()-start//320
                torch.testing.assert_close(output[0], logits[0,ids].log_softmax(-1), rtol=0, atol=0)
        self.assertTrue(different)
        np.testing.assert_allclose(np.diff(times), .02, atol=1e-12)
        self.assertAlmostEqual(times[0], .0125)

    def test_reset_and_invalid_packet(self):
        stream = ReceivedStream(self.model)
        first = stream.accept(torch.zeros(PACKET))
        stream.accept(torch.ones(PACKET)*.1)
        stream.reset()
        replay = stream.accept(torch.zeros(PACKET))
        for a,b in zip(first,replay):
            self.assertTrue(torch.equal(a,b))
        for packet in (torch.zeros(PACKET-1), torch.full((PACKET,), float('nan')), torch.ones(PACKET)*1.1):
            with self.assertRaises(ValueError):
                stream.accept(packet)


if __name__ == '__main__':
    unittest.main()
