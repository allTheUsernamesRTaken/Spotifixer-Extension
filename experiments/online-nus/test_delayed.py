import unittest
from delayed import intervals,pick


class DelayedTests(unittest.TestCase):
    def test_complete_lines_and_word_gaps(self):
        observation={'prefix_end':5.,'word_times_ok':True,
            'word_times':[[10,.1,.4],[11,.7,1.],[12,3.,3.4]]}
        # Line1 still lacks its final supplied word. Never infer a full-song
        # completion or stretch line0 across the inter-line silence.
        result=intervals(observation,[10,11,12,13],[0,0,1,1])
        self.assertEqual(result,[(.1,1.,0)])
        observation['complete_intervals']=result
        self.assertEqual(pick([observation],[5.1],5.2,.8)[0],0)
        self.assertIsNone(pick([observation],[5.1],5.2,2.)[0])

    def test_received_and_availability_clocks_both_bound_prediction(self):
        old={'prefix_end':2.,'complete_intervals':[(0.,1.,0)]}
        future={'prefix_end':4.,'complete_intervals':[(0.,1.,1)]}
        self.assertEqual(pick([old,future],[2.1,4.1],3.,.5)[0],0)
        self.assertEqual(pick([old,future],[2.1,4.1],4.2,.5)[0],1)
        self.assertEqual(pick([old,future],[2.1,4.1],1.,.5),(None,None))
        with self.assertRaises(ValueError):pick([future],[1.],2.,.5)

    def test_lyric_mismatch_or_future_word_times_fail(self):
        observation={'prefix_end':1.,'word_times_ok':True,'word_times':[[11,.1,.4]]}
        with self.assertRaises(ValueError):intervals(observation,[10],[0])
        observation['word_times']=[[10,.1,1.1]]
        with self.assertRaises(ValueError):intervals(observation,[10],[0])

    def test_partial_failure_abstains_and_received_tail_can_drain(self):
        self.assertEqual(intervals({'word_times_ok':False},[10],[0]),[])
        final={'prefix_end':4.,'complete_intervals':[(3.,4.,2)]}
        self.assertEqual(pick([final],[4.1],18.5,3.5)[0],2)


if __name__=='__main__':unittest.main()
