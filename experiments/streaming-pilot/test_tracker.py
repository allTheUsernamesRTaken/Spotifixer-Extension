"""Independent graph enumeration, ambiguity, gap and epoch-reset contracts."""
import unittest
import numpy as np
from tracker import Graph, Tracker
from corpus import text_ids


def observation(label, probability=.999):
    values=np.full(29,(1-probability)/28)
    values[label]=probability
    return np.log(values)


class TrackerContracts(unittest.TestCase):
    def test_graph_against_exhaustive_paths(self):
        graph=Graph(['aa','b'])
        # Independent explicit CTC state sequence; token 28 separates lines.
        labels=[0,2,0,2,0,28,0,3,0]
        self.assertEqual(graph.labels.tolist(),labels)
        paths=[(0,1.)]
        rng=np.random.default_rng(0)
        for _ in range(5):
            probabilities=rng.dirichlet(np.ones(29))
            following=[]
            for state,weight in paths:
                for target in range(state,min(state+3,len(labels))):
                    if target==state+2 and (not labels[target] or labels[target]==labels[state]): continue
                    following.append((target,weight*probabilities[labels[target]]))
            paths=following
            expected=np.zeros(len(labels))
            for state,weight in paths: expected[state]+=weight
            expected/=expected.sum()
            graph.step(np.log(probabilities))
            np.testing.assert_allclose(np.exp(graph.mass),expected,atol=1e-12)
        self.assertEqual(graph.lines[4],-1)
        self.assertEqual(graph.lines[8],-1)

    def test_repeat_ambiguity_after_seek(self):
        tracker=Tracker(['same line','same line']);tracker.reset(seeking=True)
        frames=[observation(label) for token in text_ids('same') for label in (0,token)]
        times=np.arange(1,len(frames)+1)*.02
        result=tracker.accept(frames,np.ones(len(frames)),times,times[-1]+.24)
        self.assertIsNone(result['line_index'])
        self.assertLess(result['conditional_line_mass'],.6)

    def test_silence_and_reset(self):
        tracker=Tracker(['abc','xyz'])
        frames=[observation(label) for token in text_ids('abc') for label in (0,token)]
        times=np.arange(1,len(frames)+1)*.02
        result=tracker.accept(frames,np.ones(len(frames)),times,times[-1]+.01)
        self.assertEqual(result['line_index'],0)
        silence=np.repeat(observation(0)[None],40,axis=0)
        later=times[-1]+np.arange(1,41)*.02
        result=tracker.accept(silence,np.zeros(40),later,later[-1]+.01)
        self.assertIsNone(result['line_index'])
        tracker.reset(seeking=True)
        self.assertEqual(tracker.last_time,-1)
        self.assertEqual(tracker.history,[])
        self.assertEqual(tracker.recoveries,0)

    def test_wrong_token_evidence_expires(self):
        tracker=Tracker(['abc','xyz'])
        frames=[observation(label) for token in text_ids('abc') for label in (0,token)]
        times=np.arange(1,len(frames)+1)*.02
        tracker.accept(frames,np.ones(len(frames)),times,times[-1]+.01)
        # Singing activity alone cannot keep an old line displayed indefinitely.
        frames=np.repeat(observation(18)[None],80,axis=0)  # q, absent from both lines
        times=times[-1]+np.arange(1,81)*.02
        result=tracker.accept(frames,np.ones(80),times,times[-1]+.01)
        self.assertIsNone(result['line_index'])

    def test_invalid_observations(self):
        tracker=Tracker(['a'])
        with self.assertRaises(ValueError): tracker.accept(np.zeros((1,29)),[1],[.1],.2)
        with self.assertRaises(ValueError): tracker.accept([observation(2)],[2],[.1],.2)
        with self.assertRaises(ValueError): tracker.accept([observation(2)],[1],[.3],.2)

    def test_confident_wrong_line_with_common_letters_does_not_disable_recovery(self):
        lines=['a'*120,'b'*120,'the quiet river winds through the valley and bright yellow flowers open as the morning sun rises above the distant hills']
        frames=np.asarray([observation(value) for token in text_ids(lines[2]) for value in (0,token)])
        times=(np.arange(len(frames))+.5)*.02
        tracker=Tracker(lines);events=[]
        for start in range(0,len(frames),12):
            right=min(len(frames),start+12)
            events.append(tracker.accept(frames[start:right],np.ones(right-start),times[start:right],right*.02))
        self.assertTrue(any(e['recovered'] for e in events))
        self.assertEqual(events[-1]['line_index'],2)
        self.assertEqual(tracker.recoveries,1)

    def test_seek_into_middle_of_line_and_repeated_suffix_ambiguity(self):
        suffix='yellow river'
        frames=np.asarray([observation(value) for token in text_ids(suffix) for value in (0,token)])
        times=(np.arange(len(frames))+.5)*.02
        for lines,expected in ((['elsewhere','the quiet '+suffix+' bends','another'],1),
                               (['first '+suffix,'second '+suffix],None)):
            tracker=Tracker(lines);tracker.reset(seeking=True)
            result=tracker.accept(frames,np.ones(len(frames)),times,len(frames)*.02)
            self.assertEqual(result['line_index'],expected)

    def test_global_search_cannot_beat_same_line_local_evidence_or_run_every_packet(self):
        lines=['the quiet river winds through the valley and bright yellow flowers open as the morning sun rises above the distant hills','a'*120]
        frames=np.asarray([observation(value) for token in text_ids(lines[0]) for value in (0,token)])
        times=(np.arange(len(frames))+.5)*.02
        tracker=Tracker(lines);checks=[]
        for start in range(0,len(frames),12):
            right=min(len(frames),start+12);before=tracker.next_recovery
            result=tracker.accept(frames[start:right],np.ones(right-start),times[start:right],right*.02)
            self.assertFalse(result['recovered'])
            if before is not None and tracker.next_recovery!=before:checks.append(right*.02)
        self.assertLessEqual(len(checks),2)
        if len(checks)>1:self.assertGreaterEqual(min(np.diff(checks)),1.)
        self.assertEqual(tracker.recoveries,0)


if __name__=='__main__': unittest.main()
