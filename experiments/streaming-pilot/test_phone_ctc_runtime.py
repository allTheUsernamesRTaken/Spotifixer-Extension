import unittest
import json
import tempfile
from pathlib import Path
from argparse import Namespace
from time import time
import numpy as np
import torch
from phone_ctc_runtime import PhoneCtcGraph,PhoneCtcAcoustic,PhoneCtcStream,PhoneCtcTracker
from retrack_phone import retrack


class PhoneCtcRuntimeContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_complete_ctc_paths_equal_independent_library_for_repeated_phones(self):
        lp=torch.tensor(np.random.default_rng(15).normal(size=(5,40)),dtype=torch.float64).log_softmax(-1)
        for tokens in ([1],[1,1],[1,2]):
            graph=PhoneCtcGraph(tokens,[0]*len(tokens),1)
            for row in lp.numpy():graph.step(row)
            complete=np.logaddexp.reduce(graph.mass[-2:])+graph.score
            expected=-torch.nn.functional.ctc_loss(lp[:,None],torch.tensor(tokens),[5],[len(tokens)],reduction='sum')
            self.assertAlmostEqual(complete,float(expected),places=12)
        graph=PhoneCtcGraph([1,1],[0,0],1)
        for _ in range(2):graph.step(np.full(40,-np.log(40)))
        self.assertTrue(np.isneginf(graph.mass[-2:]).all())

    def test_internal_blanks_have_line_identity_and_seek_repeats_stay_ambiguous(self):
        graph=PhoneCtcGraph([1,2,1,2],[0,0,1,1],2)
        self.assertEqual(graph.lines.tolist(),[-1,0,0,0,-1,1,1,1,-1])
        tracker=PhoneCtcTracker([1,2,1,2],[0,0,1,1],2);tracker.reset(seeking=True)
        probs=np.full((100,40),-20.);probs[:,0]=0.;probs-=np.logaddexp.reduce(probs,axis=1,keepdims=True)
        value=tracker.accept(probs,np.ones(100),np.arange(100)*.02+.0125,2.02)
        self.assertIsNone(value['line_index']);self.assertFalse(tracker.localized)
        self.assertNotIn('rolling_match_log_ratio',value)

    def test_trailing_blank_identity_does_not_change_ctc_paths_or_replace_voice_gating(self):
        gap=PhoneCtcGraph([1,2],[0,1],2)
        held=PhoneCtcGraph([1,2],[0,1],2,end_blank_line='previous_line')
        self.assertEqual(held.lines.tolist(),[-1,0,0,1,1])
        lp=torch.tensor(np.random.default_rng(19).normal(size=(8,40)),dtype=torch.float64).log_softmax(-1).numpy()
        for row in lp:gap.step(row);held.step(row)
        np.testing.assert_array_equal(gap.mass,held.mass);self.assertEqual(gap.score,held.score)
        def observations(labels):
            values=np.full((len(labels),40),-20.);values[np.arange(len(labels)),labels]=0.
            return values-np.logaddexp.reduce(values,axis=1,keepdims=True)
        tracker=PhoneCtcTracker([1],[0],1,end_blank_line='previous_line')
        result=tracker.accept(observations([1]+[0]*24),np.ones(25),np.arange(25)*.02+.0125,.5)
        self.assertEqual(result['line_index'],0)  # Trailing blank during a sung tail.
        result=tracker.accept(observations([0]*30),np.zeros(30),np.arange(25,55)*.02+.0125,1.1)
        self.assertIsNone(result['line_index']);self.assertFalse(result['display_gates']['recent_voice'])

    def test_real_sequence_blank_is_used_and_packet_reset_future_contracts_hold(self):
        model=PhoneCtcAcoustic(seed=3).eval()
        with torch.no_grad():model.sequence_blank.weight.zero_();model.sequence_blank.bias.fill_(40.);model.ctc.bias[0]=-40.
        pcm=np.random.default_rng(3).normal(0,.02,16013).astype(np.float32)
        def run(size,values):
            stream=PhoneCtcStream(model);out=[];times=[]
            for first in range(0,len(values),size):
                p,v,t=stream.accept(values[first:first+size]);out.append(p);times.append(t)
            return torch.cat(out),torch.cat(times)
        a,at=run(3840,pcm);b,bt=run(997,pcm)
        self.assertTrue(bool((a.exp()[:,0]>.999).all()))  # Dense silence bias is opposite.
        torch.testing.assert_close(a,b,atol=3e-5,rtol=3e-5);torch.testing.assert_close(at,bt,atol=0,rtol=0)
        prefix,pt=run(997,pcm[:9000]);torch.testing.assert_close(prefix,a[:len(prefix)],atol=3e-5,rtol=3e-5)
        self.assertLessEqual(float(pt[-1])+.0125,9000/16000)
        stream=PhoneCtcStream(model);stream.accept(pcm[:3840]);stream.reset()
        reset,_,rt=stream.accept(pcm[:997]);fresh,_,ft=PhoneCtcStream(model).accept(pcm[:997])
        torch.testing.assert_close(reset,fresh,atol=0,rtol=0);torch.testing.assert_close(rt,ft,atol=0,rtol=0)

    def test_dense_retracker_rejects_real_ctc_blank_before_interpreting_emissions(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);(root/'run.json').write_text(json.dumps({'architecture':'mel_phone_sequence_ctc'}))
            with self.assertRaisesRegex(ValueError,'CTC blank'):
                retrack(Namespace(replay=root,output=root/'invalid',deadline=time()+10,null_gate=False))
            self.assertFalse((root/'invalid').exists())


if __name__=='__main__':unittest.main()
