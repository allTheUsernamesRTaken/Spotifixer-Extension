import unittest
import numpy as np
import torch
from phone_onset_hmm import OnsetPhoneGraph
from phone_onset_path_loss import onset_phone_path_loss


class OnsetPathLossContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_complete_loss_matches_frozen_numpy_runtime_paths_with_repeated_phones(self):
        rng=np.random.default_rng(17);dense=torch.tensor(rng.normal(size=(5,40)),dtype=torch.float64,requires_grad=True)
        onset=torch.tensor(rng.normal(size=5),dtype=torch.float64,requires_grad=True)
        voice=torch.tensor(rng.normal(size=5),dtype=torch.float64,requires_grad=True)
        weight=12.;tokens=[1,1,2]
        value=onset_phone_path_loss(dense,onset,voice,tokens,[1.]*40,weight)
        graph=OnsetPhoneGraph(tokens,[0]*len(tokens),1,np.full(40,.8))
        probability=(onset.detach()-np.log(weight)).sigmoid().numpy();activity=voice.detach().sigmoid().numpy()
        for row,boundary,active in zip(dense.detach().log_softmax(-1).numpy(),probability,activity):graph.step(row,float(boundary),float(active))
        expected=-(np.logaddexp.reduce(graph.mass[-2:])+graph.score)/len(dense)
        self.assertAlmostEqual(float(value.detach()),expected,places=12)
        value.backward()
        for item in (dense,onset,voice):self.assertTrue(torch.isfinite(item.grad).all());self.assertGreater(float(item.grad.abs().sum()),0)

    def test_finite_difference_gradients_do_not_invent_unreachable_state_paths(self):
        generator=torch.Generator().manual_seed(18)
        dense=torch.randn(3,40,generator=generator,dtype=torch.float64,requires_grad=True)
        onset=torch.randn(3,generator=generator,dtype=torch.float64,requires_grad=True)
        voice=torch.randn(3,generator=generator,dtype=torch.float64,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda d,o,v:onset_phone_path_loss(d,o,v,[1,1],[1.]*40,12.),(dense,onset,voice),eps=1e-6,atol=1e-5))

    def test_empty_author_gap_is_dense_silence_not_ctc_or_phone_event_blank(self):
        dense=torch.zeros(4,40,requires_grad=True);onset=torch.zeros(4,requires_grad=True);voice=torch.zeros(4,requires_grad=True)
        value=onset_phone_path_loss(dense,onset,voice,[],[1.]*40,12.)
        torch.testing.assert_close(value,-dense.log_softmax(-1)[:,0].mean());value.backward()
        self.assertTrue(bool((onset.grad==0).all()));self.assertTrue(bool((voice.grad==0).all()))
        self.assertTrue(bool((dense.grad[:,0]<0).all()))
        with self.assertRaisesRegex(ValueError,'Fewer frames'):
            onset_phone_path_loss(dense[:1],onset[:1],voice[:1],[1,2],[1.]*40,12.)


if __name__=='__main__':unittest.main()
