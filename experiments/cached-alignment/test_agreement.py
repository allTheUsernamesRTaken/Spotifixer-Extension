import unittest
from evaluate_agreement import agreement, measure


class Tests(unittest.TestCase):
    def test_disagreement_abstains_without_shifting_or_dropping_lines(self):
        primary = [{'text': 'first', 'start': 1., 'end': 2., 'enabled': True},
                   {'text': 'second', 'start': 5., 'end': 7., 'enabled': True}]
        comparison = [{'text': 'first', 'start': 1.2, 'end': 2.3},
                      {'text': 'second', 'start': 9., 'end': 10.}]
        result = agreement(primary, comparison)
        self.assertEqual(len(result), 2)
        self.assertTrue(result[0]['enabled'])
        self.assertFalse(result[1]['enabled'])
        self.assertEqual(result[1]['start'], 5.)
        reference = [{'text': 'first', 'start': 1., 'end': 2.}, {'text': 'second', 'start': 5., 'end': 7.}]
        report = measure(result, reference, 12.)
        self.assertEqual(report['line_count'], 2)
        self.assertAlmostEqual(report['correct_line_coverage'], 1 / 3)
        self.assertEqual(report['unacquired_lines'], 1)

    def test_failed_comparator_abstains_and_wrong_text_is_rejected(self):
        primary = [{'text': 'line', 'start': 1., 'end': 2., 'enabled': True}]
        self.assertFalse(agreement(primary, None)[0]['enabled'])
        with self.assertRaises(ValueError):
            agreement(primary, [{'text': 'wrong', 'start': 1., 'end': 2.}])


if __name__ == '__main__':
    unittest.main()
