import tempfile
from pathlib import Path
import unittest
import wave
import numpy as np
from tracker import Tracker, Config
from acoustic import received_packets
from timeline import schedule, score
from lag_tracker import LagTracker


def log_frames(ids, count=4):
    result = np.full((len(ids), count), .001)
    result[np.arange(len(ids)), ids] = .997
    return np.log(result / result.sum(1, keepdims=True))


class Tests(unittest.TestCase):
    def test_repeated_char_requires_blank(self):
        tracker = Tracker(["aa", "b"], ["-", "a", "b"], Config(margin=0, hold_seconds=5))
        tracker.accept(log_frames([1, 1], 3), [.02, .04], .05)
        self.assertLess(tracker.scores[5], -5)
        tracker.accept(log_frames([0, 1, 0, 2], 3), [.06, .08, .10, .12], .13)
        self.assertEqual(tracker.line_for_state[tracker.scores.argmax()], 1)

    def test_future_frames_and_duplicate_endpoint_rejected(self):
        tracker = Tracker(["a"], ["-", "a"])
        with self.assertRaises(ValueError):
            tracker.accept(log_frames([1], 2), [.3], .24)
        tracker.accept(log_frames([1], 2), [.2], .24)
        with self.assertRaises(ValueError):
            tracker.accept(log_frames([1], 2), [.2], .24)

    def test_silence_abstains_without_consuming_lyrics(self):
        tracker = Tracker(["ab", "ab"], ["-", "a", "b"])
        result = tracker.accept(log_frames([0] * 12, 3), np.arange(12) * .02, .24)
        self.assertIsNone(result["line_index"])
        self.assertEqual(result["best_line"], -1)

    def test_resampling_has_no_future_packet_dependency(self):
        with tempfile.TemporaryDirectory() as directory:
            outputs = []
            for variant in (0, 1):
                path = Path(directory) / f"{variant}.wav"
                samples = np.zeros(44100, dtype="<i2")
                samples[10584:] = 30000 * variant
                with wave.open(str(path), "wb") as out:
                    out.setnchannels(1); out.setsampwidth(2); out.setframerate(44100)
                    out.writeframes(samples.tobytes())
                outputs.append(next(received_packets(path))[1])
            np.testing.assert_array_equal(*outputs)
            self.assertEqual(len(outputs[0]), 3840)

    def test_timeline_availability_includes_latency_and_delay(self):
        event = {"model_time":1.1,"source_prefix_end":1.4,"compute_available_at":1.5,"line_index":0}
        reference = [{"text":"a","start":1.,"end":2.}]
        self.assertAlmostEqual(score(schedule([event],0),reference,3,0)["correct_line_coverage"],.5)
        self.assertAlmostEqual(score(schedule([event],1),reference,3,1)["correct_line_coverage"],.9)
        with self.assertRaises(ValueError):
            score([{**event,"visible_at":1.3}],reference,3,0)

    def test_timeline_matches_original_integral_without_playback_delay(self):
        from evaluate import evaluate
        original, timeline = [],[]
        for i,index in enumerate([None,0,1,None]):
            end = (i+1)*.5
            original.append({"sequence":i,"prefix_end":end,"window_start":0.,"window_end":end,
                             "inference_start":end,"inference_seconds":.1,"service_seconds":.1,
                             "queue_seconds":0.,"available_at":end+.1,"line_index":index})
            timeline.append({"source_prefix_end":end,"model_time":end-.24,"compute_available_at":end+.1,
                             "visible_at":end+.1,"line_index":index})
        reference = [{"text":"a","start":.8,"end":1.4},{"text":"b","start":1.3,"end":2.4}]
        a,b = evaluate(original,reference,3),score(timeline,reference,3,0)
        for key in ["correct_line_coverage","accuracy_when_predicting","sung_abstention_rate","unacquired_lines"]:
            self.assertAlmostEqual(a[key],b[key])

    def test_zero_lag_preserves_viterbi_scores_with_deletions(self):
        config = Config(token_bonus=2,deletion_cost=3,margin=0)
        plain = Tracker(["ab","ab"],["-","a","b"],config)
        lag = LagTracker(["ab","ab"],["-","a","b"],config,0)
        probs = log_frames([0,1,0,2,0,1,0,2,0],3)
        times = np.arange(len(probs))*.02+.0125
        a,b = plain.accept(probs,times,.24),lag.accept(probs,times,.24,True)
        np.testing.assert_allclose(plain.scores,lag.scores)
        self.assertEqual(a["best_line"],b["best_line"])
        self.assertEqual(len(b["timeline"]),len(times))

    def test_lag_prediction_has_explicit_older_frame(self):
        lag = LagTracker(["ab","ab"],["-","a","b"],Config(margin=0),.04)
        result = lag.accept(log_frames([0,1,0,2,0],3),np.arange(5)*.02+.0125,.12,True)
        self.assertEqual(len(result["timeline"]),3)
        self.assertAlmostEqual(result["model_time"],.0525)


if __name__ == "__main__":
    unittest.main()
