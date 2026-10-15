import json
from pathlib import Path
import tempfile
import unittest
from risk_inference import RiskModel, FEATURES, extract_features, quantile


class Tests(unittest.TestCase):
    def test_low_score_retains_the_line_and_supported_boundaries(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.json'
            profile = {'schema': 1, 'features': FEATURES, 'passes_nested_regression_gate': True,
                'feature_mean': [0.] * 10, 'feature_scale': [1.] * 10, 'coefficients': [0.] * 10,
                'intercept': 0., 'threshold': .8}
            path.write_text(json.dumps(profile))
            segments = [{'text': 'line', 'start': .03, 'end': .12, 'enabled': True,
                         'words': [{'word': 'LINE', 'start': .03, 'end': .12}]}]
            result, decisions = RiskModel(path).apply(segments, [1.] * 10, .3)
            self.assertEqual(result[0]['text'], 'line')
            self.assertEqual(result[0]['start'], .03)
            self.assertFalse(result[0]['enabled'])
            self.assertEqual(decisions[0]['score'], .5)
            profile['passes_nested_regression_gate'] = False
            path.write_text(json.dumps(profile))
            with self.assertRaises(ValueError):
                RiskModel(path)

    def test_feature_values_and_invalid_frame_span(self):
        self.assertEqual(quantile([0., 1., 2., 3.], .1), .30000000000000004)
        segments = [{'start': .03, 'end': .12, 'enabled': True,
                     'words': [{'word': 'AA', 'start': .03, 'end': .12}]}]
        values = extract_features(segments, list(map(float, range(10))), .3)[0]
        self.assertEqual(values[0], 2.)
        self.assertAlmostEqual(values[5], .09)
        with self.assertRaises(ValueError):
            extract_features(segments, [1.] * 10, 30.)


if __name__ == '__main__':
    unittest.main()
