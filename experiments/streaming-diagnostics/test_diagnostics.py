"""Tests for diagnostic assumptions, not acoustic performance."""
import unittest
from diagnose import active_line, received_words, sampled_line_events, zero_delay
from evaluate import evaluate


class DiagnosticTests(unittest.TestCase):
    def test_word_oracle_waits_for_word_completion_and_drops_left_partial(self):
        words = [{"text": "old", "start": 0, "end": 1},
                 {"text": "done", "start": 1, "end": 2},
                 {"text": "future", "start": 2, "end": 3}]
        self.assertEqual([word["text"] for word in received_words(words, 1, 2)], ["done"])

    def test_overlap_choice_is_explicit_and_silence_abstains(self):
        reference = [{"start": 0, "end": 3}, {"start": 2, "end": 4}]
        self.assertEqual(active_line(reference, 2.5), 1)
        self.assertIsNone(active_line(reference, 4))

    def test_dense_oracle_retains_cadence_and_partial_endpoint(self):
        reference = [{"text": "one", "start": 0.3, "end": 1.7}]
        events = sampled_line_events(reference, 2.1, 0.5)
        self.assertEqual([event["prefix_end"] for event in events], [0.5, 1.0, 1.5, 2.0, 2.1])
        self.assertAlmostEqual(evaluate(events, reference, 2.1)["correct_line_coverage"], 1.2 / 1.4)

    def test_zero_delay_is_counterfactual_copy_and_reproduces_causal_contract(self):
        events = [{"sequence": 0, "prefix_end": 2, "window_start": 0, "window_end": 2,
                   "inference_start": 2, "inference_seconds": 2, "service_seconds": 2,
                   "queue_seconds": 0, "available_at": 4, "line_index": 0,
                   "boundary": None, "revisions": [], "error": None}]
        references = [{"text": "one", "start": 2, "end": 4}]
        changed = zero_delay(events)
        self.assertEqual(events[0]["available_at"], 4)
        self.assertEqual(evaluate(events, references, 5)["correct_line_coverage"], 0)
        self.assertEqual(evaluate(changed, references, 5)["correct_line_coverage"], 1)


if __name__ == "__main__":
    unittest.main()
