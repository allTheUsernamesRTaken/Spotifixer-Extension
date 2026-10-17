"""Independent dense-HMM recurrence and received-only recovery/gap contracts."""
import copy
import unittest
import numpy as np
from phone_alignment import PhoneGraph,PhoneTracker,pronounce
from nus48e import CLASSES


def observation(label):
    values=np.full(40,.001/39);values[label]=.999;return np.log(values)


def statistics():
    return {'classes':CLASSES,'class_prior':[1/40]*40,'class_weights':[1.]*40,'stay_probabilities':[.8]*40}


class DensePhoneContracts(unittest.TestCase):
    def test_recurrence_matches_independent_markov_path_enumeration(self):
        stay=np.full(40,.8);graph=PhoneGraph([1,1,2],[0,0,1],2,stay)
        labels=[0,1,0,1,0,2,0];paths=[(0,1.)]
        for label in (1,1,0,1,2,0):
            probs=np.exp(observation(label));following=[]
            for state,weight in paths:
                if state==6:choices=[(6,1.)]
                elif state%2==0:choices=[(state,.8),(state+1,.2)]
                elif state==5:choices=[(state,.8),(state+1,.2)]
                else:choices=[(state,.8),(state+1,.2*.15),(state+2,.2*.85)]
                self.assertAlmostEqual(sum(p for _,p in choices),1.)
                for target,probability in choices:following.append((target,weight*probability*probs[labels[target]]))
            paths=following;expected=np.zeros(7)
            for state,weight in paths:expected[state]+=weight
            expected/=expected.sum();graph.step(np.log(probs))
            np.testing.assert_allclose(np.exp(graph.mass),expected,atol=1e-12,rtol=1e-12)
        graph=PhoneGraph([1,1],[0,0],1,stay)
        graph.step(observation(1));graph.step(observation(1))
        self.assertGreater(np.exp(graph.mass[3]),.01)  # Dense repeated phone can advance with no blank.

    def test_plain_lyrics_phonemes_use_only_cached_text_dictionary(self):
        tokens,lines,receipt=pronounce(['same day','same day'],{'same':[['S','EY1','M']],'day':[['D','EY1']]})
        self.assertEqual(tokens[:5],[CLASSES.index(s) for s in ('S','EY','M','D','EY')])
        self.assertEqual(tokens[:5],tokens[5:]);self.assertEqual(lines,[0]*5+[1]*5)
        self.assertTrue(all(r['method']=='cached_CMU_first_pronunciation' for r in receipt['words']))
        with self.assertRaisesRegex(ValueError,'numeric'):pronounce(['one 2'],{'one':[['W','AH1','N']]})

    def test_unigram_null_is_normalized_and_rolling_score_tracks_acoustic_compatibility(self):
        prior=np.arange(1,41,dtype=np.float64);prior/=prior.sum();weights=np.linspace(.3,2.,40)
        posterior=observation(4)-np.log(weights);posterior-=np.logaddexp.reduce(posterior)
        likelihood=np.exp(posterior)/prior
        self.assertAlmostEqual(float(np.dot(prior,likelihood)),1.)
        ratios=[]
        for observed in (1,2):
            tracker=PhoneTracker([1]*80,[0]*80,1,statistics())
            for first in range(0,96,12):
                result=tracker.accept(np.tile(observation(observed),(12,1)),np.ones(12),
                    (np.arange(first,first+12)+.5)*.02,(first+12)*.02)
            ratios.append(result['rolling_match_log_ratio'])
        self.assertGreater(ratios[0],0);self.assertLess(ratios[1],0)

    def test_silence_does_not_sustain_highlighting_and_bad_packets_do_not_mutate(self):
        tracker=PhoneTracker([1]*80,[0]*80,1,statistics())
        result=None
        for start in range(0,120,12):
            result=tracker.accept(np.tile(observation(1),(12,1)),np.ones(12),(np.arange(start,start+12)+.5)*.02,(start+12)*.02)
        self.assertEqual(result['line_index'],0)
        for start in range(120,192,12):
            result=tracker.accept(np.tile(observation(0),(12,1)),np.zeros(12),(np.arange(start,start+12)+.5)*.02,(start+12)*.02)
        self.assertIsNone(result['line_index']);self.assertFalse(result['display_gates']['recent_voice'])
        before=tracker.main.mass.copy();history=len(tracker.history)
        with self.assertRaises(ValueError):tracker.accept(np.tile(observation(1),(1,1)),np.ones(1),[1.],4.)
        np.testing.assert_array_equal(before,tracker.main.mass);self.assertEqual(history,len(tracker.history))

    def test_periodic_global_recovery_with_perfect_received_phones_and_seek_ambiguity(self):
        tracker=PhoneTracker([1]*100+[2]*100+[3,4,5,6]*60,[0]*100+[1]*100+[2]*240,3,statistics())
        emitted=[]
        for start in range(0,300,12):
            labels=np.tile([3,4,5,6],3)
            result=tracker.accept(np.stack([observation(k) for k in labels]),np.ones(12),
                (np.arange(start,start+12)+.5)*.02,(start+12)*.02);emitted.append(result)
        self.assertGreaterEqual(tracker.recoveries,1);self.assertEqual(emitted[-1]['line_index'],2)
        repeated=PhoneTracker([1,2,3,4]*20,[0]*40+[1]*40,2,statistics());repeated.reset(seeking=True)
        for start in range(0,48,12):
            repeated_result=repeated.accept(np.stack([observation(k) for k in [1,2,3,4]*3]),np.ones(12),
                (np.arange(start,start+12)+.5)*.02,(start+12)*.02)
        self.assertIsNone(repeated_result['line_index']);self.assertFalse(repeated_result['display_gates']['distinct_occurrence'])


if __name__=='__main__':unittest.main()
