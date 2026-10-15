import unittest
import numpy as np
from alignment_risk import extract_features, nonsung_exposure, Song, metrics, out_of_fold


class Tests(unittest.TestCase):
    def test_features_use_acoustic_frames_and_keep_unsupported_lines(self):
        segments = [{'start': .03, 'end': .12, 'enabled': True,
            'words': [{'word': 'AA', 'start': .03, 'end': .09}, {'word': 'BB', 'start': .09, 'end': .12}]},
            {'start': None, 'end': None, 'enabled': False}]
        features = extract_features(segments, np.arange(10, dtype=float), .3)
        self.assertAlmostEqual(features[0][0], 2.)
        self.assertAlmostEqual(features[0][5], .045)
        self.assertEqual(features[1], None)
        with self.assertRaises(ValueError):
            extract_features(segments, np.arange(10, dtype=float), 30.)

    def test_nonsung_exposure_uses_union_of_overlapping_reference_lines(self):
        projection = [{'visible_at': 0., 'line_index': 0}, {'visible_at': 8., 'line_index': None}]
        result = nonsung_exposure(projection, [{'start': 1., 'end': 4.}, {'start': 3., 'end': 6.}], 10.)
        self.assertEqual(result, {'nonsung_seconds': 5., 'predicted_nonsung_seconds': 3.})

    def test_abstention_keeps_every_line_and_sung_second_in_denominator(self):
        song = Song('one', 5., [{'enabled': True, 'start': 1., 'end': 3.}], [[1.] * 10],
                    [{'start': 1., 'end': 3., 'text': 'line'}])
        baseline = metrics([song])
        abstained = metrics([song], {'one': [.1]}, .5)
        self.assertEqual(baseline['correct_line_coverage'], 1.)
        self.assertEqual(abstained['correct_line_coverage'], 0.)
        self.assertEqual(abstained['line_count'], 1)
        self.assertEqual(abstained['sung_seconds'], 2.)
        self.assertEqual(abstained['unacquired_lines'], 1)

    def test_out_of_fold_predictions_exclude_each_artist_from_fitting(self):
        songs = [Song(str(i), 6., [{'enabled': True, 'start': 1., 'end': 4.}], [[float(i)] * 10],
                      [{'start': 1.5, 'end': 3.5, 'text': 'line'}]) for i in range(6)]
        predictions, ownership = out_of_fold(songs, 3)
        self.assertEqual(set(predictions), {s.id for s in songs})
        for fold in ownership:
            self.assertFalse(set(fold['fit']) & set(fold['test']))
        self.assertEqual(sorted(s for fold in ownership for s in fold['test']), [str(i) for i in range(6)])


if __name__ == '__main__':
    unittest.main()
