import unittest
from unittest.mock import patch
import numpy as np
import torch
from train_onset_mixtures import mixture_loss
from phone_onset_path_loss import onset_phone_path_loss


class MixtureSupervisionContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def loss(self,targets,known,voice):
        generator=torch.Generator().manual_seed(42);frames=len(known)
        dense=torch.randn(1,frames,40,generator=generator,requires_grad=True)
        onset=torch.randn(1,frames,generator=generator,requires_grad=True)
        activity=torch.randn(1,frames,generator=generator,requires_grad=True)
        example=(np.zeros(1600,dtype=np.float32),np.empty(0,dtype=np.float32),np.array(targets,dtype=np.int64),
            np.asarray(voice,dtype=np.float32),np.asarray(known,dtype=bool))
        with patch('train_onset_mixtures.mixture_example',return_value=example),patch('train_onset_mixtures.supervised_onsets',return_value=(dense,onset,activity)):
            value,detail=mixture_loss(None,None,{},torch.ones(40),torch.tensor(12.),'cpu')
        value.backward();return value,detail,dense,onset,activity

    def test_empty_gap_supervises_only_screened_interior_frames(self):
        value,detail,dense,onset,activity=self.loss([], [False,True,True,False], [0,0,0,0])
        self.assertTrue(torch.isfinite(value));self.assertEqual(detail['known_negative'],2)
        self.assertEqual(float(dense.grad[:,[0,3]].abs().sum()),0.)
        self.assertGreater(float(dense.grad[:,1:3].abs().sum()),0.)
        self.assertEqual(float(activity.grad[:,[0,3]].abs().sum()),0.)
        self.assertIsNone(onset.grad) # absence of words is not an onset-negative annotation

    def test_unscreened_empty_section_invents_no_silence_or_onset_targets(self):
        value,detail,dense,onset,activity=self.loss([], [False]*4, [0]*4)
        self.assertEqual(float(value.detach()),0.);self.assertEqual(float(dense.grad.abs().sum()),0.)
        self.assertEqual(float(activity.grad.abs().sum()),0.);self.assertIsNone(onset.grad)

    def test_actual_text_path_updates_each_head_without_phone_time_labels(self):
        value,detail,dense,onset,activity=self.loss([1,1,2], [False,True,True,False], [0,1,1,0])
        self.assertEqual(detail['canonical_phones'],3)
        for item in (dense,onset,activity):
            self.assertTrue(torch.isfinite(item.grad).all());self.assertGreater(float(item.grad.abs().sum()),0.)

    def test_training_then_no_grad_validation_preserves_scripted_recurrence(self):
        generator=torch.Generator().manual_seed(1);raw=torch.randn(20,40,generator=generator)
        onset=torch.randn(20,generator=generator);voice=torch.randn(20,generator=generator)
        for _ in range(10):
            dense=raw.clone().requires_grad_();value=onset_phone_path_loss(dense,onset,voice,[1,2,1],[1.]*40,12.)
            value.backward();self.assertTrue(torch.isfinite(dense.grad).all())
        with torch.no_grad():
            for _ in range(10):
                observed=onset_phone_path_loss(raw,onset,voice,[1,2,1],[1.]*40,12.)
                torch.testing.assert_close(observed,value.detach(),atol=0,rtol=0)


if __name__=='__main__':unittest.main()
