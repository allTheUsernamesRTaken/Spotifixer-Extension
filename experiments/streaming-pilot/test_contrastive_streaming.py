"""Causality, packet boundaries and query/loss semantics of the new pilot."""
import unittest
import random
import torch
from contrastive_model import ContrastiveAligner, contexts, section_contrastive
from model import STRIDE, RECEPTIVE
from train_contrastive import negatives, section_outputs
from train_contrastive_pairs import pairs


class ContrastiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = ContrastiveAligner().eval()

    def test_arbitrary_packets_and_future_prefix(self):
        torch.manual_seed(77)
        pcm = torch.randn(1, 16000 * 3 + 119) * .03
        with torch.no_grad():
            full, voice = self.model(pcm)
            state = None
            audio, active = [], []
            left = 0
            sizes = [1, 79, 319, 3, 3840, 17, 1601]
            i = 0
            while left < pcm.shape[-1]:
                right = min(left + sizes[i % len(sizes)], pcm.shape[-1])
                part, gate, state = self.model.forward_chunk(pcm[:, left:right], state)
                audio.append(part); active.append(gate)
                left = right; i += 1
            torch.testing.assert_close(torch.cat(audio, 1), full, atol=3e-6, rtol=3e-5)
            torch.testing.assert_close(torch.cat(active, 1), voice, atol=3e-6, rtol=3e-5)
            altered = pcm.clone(); altered[:, 16000:] = torch.randn_like(altered[:, 16000:])
            prefix, prefix_voice = self.model(altered)
            received = (16000 - RECEPTIVE) // STRIDE + 1
            torch.testing.assert_close(prefix[:, :received], full[:, :received], atol=0, rtol=0)
            torch.testing.assert_close(prefix_voice[:, :received], voice[:, :received], atol=0, rtol=0)

    def test_finite_past_priming_matches_continuous(self):
        torch.manual_seed(19)
        pcm = torch.randn(1, 16000 * 5) * .04
        first = 170
        prefix_frames = self.model.audio_context_frames
        start = (first - prefix_frames) * STRIDE
        left = first * STRIDE
        with torch.no_grad():
            whole, _ = self.model(pcm)
            before, _, state = self.model.forward_chunk(pcm[:, start:left])
            crop, _, _ = self.model.forward_chunk(pcm[:, left:left + 16000], state)
            dropped = prefix_frames - before.shape[1]
            expected = whole[:, first:first + (16000 - RECEPTIVE) // STRIDE + 1]
            torch.testing.assert_close(crop[:, dropped:], expected, atol=3e-6, rtol=3e-5)

    def test_context_boundaries_repeated_phones_and_gap_loss(self):
        self.assertEqual(contexts([2, 2]), [(40, 40, 2, 2, 40), (40, 2, 2, 40, 40)])
        self.assertEqual(contexts([]), [])
        with self.assertRaises(ValueError): contexts([0, 2])
        audio = torch.eye(2, requires_grad=True)
        positive = torch.tensor([[1., 0.]])
        negative = torch.tensor([[0., -1.]])
        loss, p, n = section_contrastive(audio, positive, negative)
        self.assertEqual(float(loss.detach()), 0.)
        self.assertEqual(p.tolist(), [1.]); self.assertEqual(n.tolist(), [0.])
        gap, p, _ = section_contrastive(audio, audio.new_empty(0, 2), negative)
        self.assertEqual(float(gap.detach()), 0.); self.assertEqual(len(p), 0)
        (loss + gap).backward()
        self.assertTrue(torch.isfinite(audio.grad).all())

    def test_real_training_crop_clock_and_negative_exclusion(self):
        torch.manual_seed(881)
        pcm = torch.randn(1, 80000) * .02
        with torch.no_grad():
            continuous, voice = self.model(pcm)
            for first in (0, 1, 59, 60, 71, 100):
                left = first * STRIDE
                start = max(0, left - 60 * STRIDE)
                crop, active = section_outputs(self.model, pcm[0, left:left + 16000].numpy(),
                                                pcm[0, start:left].numpy(), 'cpu')
                torch.testing.assert_close(crop, continuous[0, first:first + len(crop)], atol=3e-6, rtol=3e-5)
                torch.testing.assert_close(active, voice[0, first:first + len(active)], atol=3e-6, rtol=3e-5)
        positive = contexts([1, 2, 3])
        local = set(positive + contexts([4, 5, 6]))
        global_queries = sorted(local | set(contexts([7, 8, 9])))
        chosen = negatives(positive, local, global_queries, random.Random(7), count=6)
        self.assertTrue(set(chosen).isdisjoint(positive))
        self.assertEqual(len(chosen), len(set(chosen)))
        self.assertTrue((set(local) - set(positive)).issubset(chosen))

    def test_balanced_matching_text_only_floor_and_pair_exclusions(self):
        queries = torch.eye(2)
        for constant in (-1., 0., .25, .5, .75, 1.):
            same_audio = torch.full((2, 2), constant)
            a, _, _ = section_contrastive(same_audio, queries[:1], queries[1:])
            b, _, _ = section_contrastive(same_audio, queries[1:], queries[:1])
            self.assertGreaterEqual(float((a + b) / 2), .5)
        rows = [{'id': 'song', 'line': 0, 'left': 0, 'right': 16000,
                 'text': 'first actual phrase', 'targets': list(range(1, 13))},
                {'id': 'song', 'line': 1, 'left': 16000, 'right': 32000,
                 'text': 'another distinct phrase', 'targets': list(range(17, 29))},
                {'id': 'song', 'line': 2, 'left': 8000, 'right': 24000,
                 'text': 'overlapping third phrase', 'targets': list(range(29, 40))}]
        prepared = pairs(rows)['song']
        self.assertEqual(len(prepared), 1)
        a, b, qa, qb = prepared[0]
        self.assertTrue(set(qa).isdisjoint(contexts(b['targets'])))
        self.assertTrue(set(qb).isdisjoint(contexts(a['targets'])))
        self.assertEqual((a['left'], b['left']), (0, 16000))


if __name__ == '__main__':
    unittest.main()
