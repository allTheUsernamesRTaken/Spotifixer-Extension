import unittest
from acoustic_rank import abstain


class AcousticRank(unittest.TestCase):
    def test_fixed_budget_retains_every_line_and_does_not_move_boundaries(self):
        segments = [{'text':str(i),'start':i*.3,'end':(i+1)*.3,'enabled':True} for i in range(40)]
        scores = [float(i) for i in range(40) for _ in range(10)]
        result = abstain(segments,scores,12.,.05)
        self.assertEqual(len(result),40)
        self.assertEqual([s['enabled'] for s in result], [False,False]+[True]*38)
        self.assertEqual([(s['start'],s['end']) for s in result],[(s['start'],s['end']) for s in segments])

    def test_short_songs_keep_lines_and_bad_acoustic_grids_fail(self):
        segments = [{'text':'line','start':0.,'end':.3,'enabled':True}]
        self.assertTrue(abstain(segments,[0.]*10,.3,.05)[0]['enabled'])
        with self.assertRaises(ValueError): abstain(segments,[],.3,.05)


if __name__ == '__main__': unittest.main()
