import unittest
import numpy as np
from causal_vocals import ReceivedVocalBuffer


class ReceivedTests(unittest.TestCase):
    def test_received_prefix_bound_and_sample_partition(self):
        seen = []
        def identity(pcm):
            seen.append(pcm.copy())
            return pcm
        front = ReceivedVocalBuffer(identity)
        packets = [np.full(16000, i, dtype=np.float32) for i in range(10)]
        packets.append(np.arange(17, dtype=np.float32))
        output = [front.push(packet) for packet in packets]
        np.testing.assert_array_equal(np.concatenate(output), np.concatenate(packets))
        self.assertEqual(front.received_samples, 160017)
        self.assertEqual(len(front.buffer), 112000)
        self.assertTrue(all(len(piece) <= 112000 for piece in seen))
        np.testing.assert_array_equal(seen[0], packets[0])

    def test_future_append_cannot_modify_emitted_packet(self):
        front = ReceivedVocalBuffer(lambda pcm: np.full_like(pcm, pcm.mean()))
        first = front.push(np.ones(16000, dtype=np.float32))
        second = front.push(np.full(16000, 3, dtype=np.float32))
        np.testing.assert_array_equal(first, np.ones(16000))
        np.testing.assert_array_equal(second, np.full(16000, 2))
        self.assertFalse(np.shares_memory(first, front.buffer))

    def test_bad_input_or_separator_grid_rejected(self):
        front = ReceivedVocalBuffer(lambda pcm: pcm)
        for pcm in ([], [float('nan')], np.zeros((2, 8)), np.zeros(16001)):
            with self.assertRaises(ValueError):
                front.push(pcm)
        with self.assertRaises(ValueError):
            ReceivedVocalBuffer(lambda pcm: pcm[:-1]).push(np.ones(100))


if __name__ == '__main__':
    unittest.main()
