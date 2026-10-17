import unittest
import numpy as np
import torch
from phone_onset_model import PhoneOnsetAcoustic
from train_phone_onsets import average_precision,onset_loss
from nus48e import parse_annotations,label_centers
from nus_phone_onsets import onset_targets


class OnsetTrainingContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_event_ranking_handles_ties_without_artificially_perfect_ap(self):
        self.assertEqual(average_precision([1,0],[.5,.5]),.5)
        self.assertEqual(average_precision([0,1],[.1,.9]),1.)
        self.assertEqual(average_precision([0,1],[.9,.1]),.5)
        self.assertIsNone(average_precision([0,0],[.1,.9]))

    def fixture(self,mask_events=False):
        rows=parse_annotations('0 1.6 sil\n1.6 3 AA\n3 4.005 T',4.005)
        centers=(np.arange(200)*320+200)/16000;dense,_=label_centers(rows,centers)
        events,known,_=onset_targets(rows,centers,dense)
        pcm=np.random.default_rng(3).normal(0,.02,64080).astype(np.float32)
        class Corpus:
            def example(self,*args):return pcm.copy(),np.empty(0,dtype=np.float32),dense.copy(),{}
        class Events:
            def target(self,record):return events.copy(),np.zeros_like(known) if mask_events else known.copy()
        return Corpus(),Events()

    def test_actual_joint_loss_trains_onsets_and_keeps_original_dense_meaning(self):
        corpus,events=self.fixture();model=PhoneOnsetAcoustic(3)
        loss,detail=onset_loss(model,corpus,events,{'id':'fixture','first':0,'frames':200},torch.ones(40),torch.tensor(12.))
        self.assertEqual(detail['positive_onsets'],2);self.assertGreater(detail['onset_BCE'],0.)
        loss.backward();self.assertGreater(float(model.onset.weight.grad.abs().sum()),0)
        self.assertGreater(float(model.ctc.weight.grad[0].abs().sum()),0)

    def test_ambiguous_event_mask_preserves_dense_supervision(self):
        corpus,events=self.fixture(mask_events=True);model=PhoneOnsetAcoustic(3)
        loss,detail=onset_loss(model,corpus,events,{'id':'fixture','first':0,'frames':200},torch.ones(40),torch.tensor(12.))
        self.assertEqual(detail['onset_BCE'],0.);loss.backward()
        self.assertEqual(float(model.onset.weight.grad.abs().sum()),0.)
        self.assertGreater(float(model.ctc.weight.grad[0].abs().sum()),0)


if __name__=='__main__':unittest.main()
