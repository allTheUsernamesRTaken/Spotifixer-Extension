import math
import unittest
from local_sync.acoustic_support import apply


class AcousticSupport(unittest.TestCase):
    def setUp(self):
        self.segments = [{'text':str(i),'start':i*.3,'end':(i+1)*.3,'enabled':True} for i in range(40)]

    def test_only_withholds_outliers_within_fixed_budget_and_keeps_text_and_boundaries(self):
        scores = [-100.]*10 + [-50.]*10 + [-25.]*10 + [0.]*370
        result, receipt = apply(self.segments,scores,12.)
        self.assertEqual(receipt['withheld_lines'],[0,1])
        self.assertEqual(len(result),len(self.segments))
        self.assertEqual([(s['text'],s['start'],s['end']) for s in result],
                         [(s['text'],s['start'],s['end']) for s in self.segments])
        self.assertEqual(sum(s['enabled'] for s in result),38)
        self.assertFalse(any(s['reason'] for s in result[2:]))

    def test_uniform_scores_short_songs_and_existing_abstentions_are_preserved(self):
        self.assertTrue(all(s['enabled'] for s in apply(self.segments,[0.]*400,12.)[0]))
        self.assertTrue(apply(self.segments[:1],[0.]*10,.3)[0][0]['enabled'])
        segments = [{**self.segments[0],'enabled':False,'start':None,'end':None}]+self.segments[1:]
        self.assertFalse(apply(segments,[0.]*400,12.)[0][0]['enabled'])
        for scores in [[], [0.]*399+[math.nan]]:
            with self.assertRaises(ValueError): apply(self.segments,scores,12.)


if __name__ == '__main__': unittest.main()
