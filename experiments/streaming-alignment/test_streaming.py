"""Mechanics regressions; actual acoustic quality is measured by batch.py."""
import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
import wave

import numpy as np

from batch import valid_completed, validate_config, wait_bounded
from engine import Config, PositionTracker, ReceivedWindow, packets
from evaluate import evaluate, validate_reference_text
from recovery import HERE, atomic_json, process_lock, sha256


def event(sequence, prefix, available, index, boundary=None):
    return {"sequence": sequence, "prefix_end": prefix, "window_start": 0, "window_end": prefix,
            "inference_start": prefix, "inference_seconds": available - prefix,
            "service_seconds": available - prefix, "queue_seconds": 0,
            "available_at": available, "line_index": index, "boundary": boundary, "revisions": [], "error": None}


class CausalityTests(unittest.TestCase):
    def test_future_audio_cannot_change_received_prefix_or_resampling(self):
        with tempfile.TemporaryDirectory() as directory:
            arrays = []
            for tail in (0, 30000):
                path = Path(directory) / f"tail-{tail}.wav"
                samples = np.concatenate((np.arange(44100 * 3, dtype=np.int16), np.full(44100, tail, dtype=np.int16)))
                with wave.open(str(path), "wb") as audio:
                    audio.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
                    audio.writeframes(samples.tobytes())
                arrays.append(list(packets(path)))
            for i in range(3):
                np.testing.assert_array_equal(arrays[0][i][1], arrays[1][i][1])
            self.assertFalse(np.array_equal(arrays[0][3][1], arrays[1][3][1]))

    def test_window_is_bounded_and_decoder_snapshot_is_independent(self):
        window = ReceivedWindow(10)
        for i in range(12):
            window.accept(i + 1, np.full(16000, i, dtype=np.float32))
        start, audio = window.snapshot()
        self.assertEqual(start, 2)
        self.assertEqual(len(audio), 160000)
        audio[:] = -100
        self.assertEqual(window.audio[0], 2)
        with self.assertRaises(ValueError):
            window.accept(14, np.zeros(16000))

    def test_worker_has_no_reference_or_evaluator_interface(self):
        tree = ast.parse((HERE / "run_song.py").read_text())
        imported = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        self.assertNotIn("evaluate", imported)
        args = subprocess.run([sys.executable, str(HERE / "run_song.py"), "--help"], capture_output=True, text=True)
        self.assertEqual(args.returncode, 0)
        self.assertNotIn("--reference", args.stdout)

    def test_repeated_lines_keep_positions_using_overlap(self):
        tracker = PositionTracker(["red blue", "red blue", "green gold"], Config())
        first = [{"text": "red", "start": 0, "end": .5}, {"text": "blue", "start": .5, "end": 1}]
        self.assertEqual(tracker.select(first, 1)["line_index"], 0)
        both = first + [{"text": "red", "start": 1.5, "end": 2}, {"text": "blue", "start": 2, "end": 2.5}]
        self.assertEqual(tracker.select(both, 2.5)["line_index"], 1)
        self.assertIsNone(tracker.select(both, 7)["line_index"])


class EvaluationTests(unittest.TestCase):
    def test_display_precision_counts_false_gap_highlights(self):
        reference = [{"text": "a", "start": 1, "end": 3}]
        result = evaluate([event(0, .5, 1, 0)], reference, 4)
        self.assertEqual(result["accuracy_when_predicting"], 1)
        self.assertEqual(result["displayed_seconds"], 3)
        self.assertAlmostEqual(result["display_precision"], 2 / 3)
        self.assertEqual(result["predicted_nonsung_seconds"], 1)

    def test_display_precision_abstention_and_correct_gap_clearing(self):
        reference = [{"text": "a", "start": 1, "end": 3}]
        empty = evaluate([event(0, .5, 1, None)], reference, 4)
        self.assertEqual(empty["displayed_seconds"], 0)
        self.assertIsNone(empty["display_precision"])
        result = evaluate([event(0, .5, 1, 0), event(1, 3, 3, None)], reference, 4)
        self.assertEqual(result["displayed_seconds"], 2)
        self.assertEqual(result["display_precision"], 1)
        self.assertEqual(result["accuracy_when_predicting"], 1)

    def test_display_precision_counts_overlapping_reference_time_once(self):
        reference = [{"text": "a", "start": 1, "end": 3}, {"text": "b", "start": 2, "end": 4}]
        result = evaluate([event(0, .5, 1, 0), event(1, 3, 3, 1)], reference, 4)
        self.assertEqual(result["predicted_sung_seconds"], 4)
        self.assertEqual(result["accuracy_when_predicting"], .75)
        self.assertEqual(result["displayed_seconds"], 3)
        self.assertEqual(result["display_precision"], 1)

    def test_prediction_is_not_credited_before_availability(self):
        reference = [{"text": "alpha", "start": 0, "end": 4}]
        result = evaluate([event(0, 1, 3, 0, 0)], reference, 4)
        self.assertAlmostEqual(result["correct_line_coverage"], .25)
        self.assertAlmostEqual(result["sung_abstention_rate"], .75)
        self.assertAlmostEqual(result["stable_acquisition_delay_seconds"]["p50"], 3)

    def test_delayed_correction_does_not_rewrite_history(self):
        reference = [{"text": "a", "start": 0, "end": 2}, {"text": "b", "start": 2, "end": 6}]
        events = [event(0, 1, 1.5, 0, .5), event(1, 2.7, 3, 1, 2.5), event(2, 4, 5, 1, 2)]
        events[-1]["revisions"] = [{"line_index": 1, "previous_start": 2.5, "revised_start": 2}]
        result = evaluate(events, reference, 6)
        self.assertAlmostEqual(result["correct_seconds"], 3.5)
        self.assertEqual(result["revisions"], 1)
        self.assertEqual(result["boundary_events"][-1]["available_at"], 5)
        self.assertAlmostEqual(result["first_emitted_boundary_error_seconds"]["p50"], .5)
        self.assertAlmostEqual(result["final_revised_boundary_error_seconds_retrospective"]["p50"], .25)

    def test_failed_and_abstaining_songs_stay_in_denominator(self):
        reference = [{"text": "a", "start": 1, "end": 3}, {"text": "b", "start": 4, "end": 6}]
        result = evaluate([], reference, 7, "failed")
        self.assertEqual(result["correct_line_coverage"], 0)
        self.assertEqual(result["sung_abstention_rate"], 1)
        self.assertEqual(result["unacquired_lines"], 2)
        self.assertIsNone(result["stable_acquisition_delay_seconds"]["p95"])

    def test_partial_failure_cannot_hold_last_prediction_through_future_audio(self):
        reference = [{"text": "a", "start": 1, "end": 7}]
        events = [event(0, 1, 2, 0), event(1, 3, 4, 0)]
        result = evaluate(events, reference, 8, "failed")
        self.assertEqual(result["correct_seconds"], 2)
        self.assertAlmostEqual(result["sung_abstention_rate"], 4 / 6)

    def test_reference_text_and_line_order_must_match(self):
        reference = [{"text": "Hello, world"}, {"text": "again"}]
        validate_reference_text(reference, ["hello world", "Again"])
        with self.assertRaises(ValueError):
            validate_reference_text(reference, ["again", "hello world"])
        with self.assertRaises(ValueError):
            validate_reference_text(reference, ["hello world"])

    def test_backlog_and_nonfinite_contract_is_rejected(self):
        reference = [{"text": "a", "start": 0, "end": 8}]
        events = [event(0, 2, 5, 0), event(1, 4, 6, 0)]
        with self.assertRaises(ValueError):
            evaluate(events, reference, 8)
        events[1].update(inference_start=5, inference_seconds=1, service_seconds=1, queue_seconds=1)
        result = evaluate(events, reference, 8)
        self.assertEqual(result["queue_seconds"]["max"], 1)
        events[1]["available_at"] = float("nan")
        with self.assertRaises(ValueError):
            evaluate(events, reference, 8)

    def test_jumps_silence_and_overlapping_sung_intervals(self):
        refs = [{"text": "a", "start": 1, "end": 3}, {"text": "b", "start": 2, "end": 4},
                {"text": "c", "start": 5, "end": 6}]
        events = [event(0, .1, .2, 0), event(1, 3, 3.5, 2)]
        result = evaluate(events, refs, 7)
        self.assertEqual(result["sung_seconds"], 5)
        self.assertEqual(result["incorrect_jumps"], 1)
        self.assertAlmostEqual(result["nonsung_seconds"], 3)
        self.assertAlmostEqual(result["predicted_nonsung_seconds"], 2.8)


class RecoveryTests(unittest.TestCase):
    def test_utc_watchdog_stops_owned_worker(self):
        child = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(60)"],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with self.assertRaises(TimeoutError):
            wait_bounded(child, time.time() + .15)
        self.assertIsNotNone(child.poll())

    def test_duplicate_or_escaping_queue_ids_are_rejected(self):
        for jobs in [[{"id": "../escape"}], [{"id": "same"}, {"id": "same"}]]:
            with self.assertRaises(ValueError):
                validate_config({"jobs": jobs})

    def test_os_lock_prevents_second_writer_and_releases(self):
        with tempfile.TemporaryDirectory() as directory:
            lock = Path(directory) / "lock"
            script = "import sys;from recovery import process_lock;\nwith process_lock(sys.argv[1]): print('acquired')"
            with process_lock(lock):
                result = subprocess.run([sys.executable, "-c", script, str(lock)], cwd=HERE, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
            result = subprocess.run([sys.executable, "-c", script, str(lock)], cwd=HERE, capture_output=True)
            self.assertEqual(result.returncode, 0)

    def test_resume_requires_matching_hashes_and_complete_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "events.jsonl").write_text("event")
            atomic_json(output / "run.json", {"status": "complete", "events_sha256": sha256(output / "events.jsonl")})
            atomic_json(output / "evaluation.json", {})
            identity = {"code_hash": "original", "input_hashes": {"audio": "a"}, "config_hash": "b"}
            atomic_json(output / "receipt.json", {"identity": identity, "events_sha256": sha256(output / "events.jsonl"),
                        "run_sha256": sha256(output / "run.json"), "evaluation_sha256": sha256(output / "evaluation.json")})
            self.assertTrue(valid_completed(output, identity))
            self.assertFalse(valid_completed(output, {**identity, "code_hash": "changed"}))
            (output / "events.jsonl").write_text("partial")
            self.assertFalse(valid_completed(output, identity))


if __name__ == "__main__":
    unittest.main(verbosity=2)
