"""Actual model gradients distinguish human-frame silence from sequence blank."""
import unittest
import numpy as np
import torch
from nus48e import parse_annotations,label_centers
from nus_phone_sequences import sequence_target
from phone_sequence import PhoneSequenceAcoustic
from train_nus_phone_ctc import joint_loss


class JointHumanPhoneLossContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def fixture(self,ambiguous=False,silence=False):
        text='0 1.6 sil\n1.6 3.0 AA\n3.0 4.005 T\n'
        if silence:text='0 4.005 sil\n4.005 4.1 AA\n'
        if ambiguous:text+='4.005 4.005 sp\n'  # Harmless zero word marker.
        rows=parse_annotations(text,4.1 if silence else 4.005)
        if ambiguous:rows.insert(1,{'start':.7,'end':.7,'phone':'AH','flags':['zero_duration_phone_mask_neighborhood_before_training']})
        centers=(np.arange(200)*320+200)/16000;labels,_=label_centers(rows,centers)
        pcm=np.random.default_rng(12).normal(0,.02,64080).astype(np.float32)
        class Corpus:
            def example(self,*args):return pcm.copy(),np.empty(0,dtype=np.float32),labels.copy(),{}
        class Sequences:
            def target(self,record):return sequence_target(rows,0.,4.005,centers,labels)
        return Corpus(),Sequences()

    def test_eligible_original_phone_sequence_trains_real_blank_and_dense_silence(self):
        model=PhoneSequenceAcoustic(12);corpus,sequences=self.fixture()
        value,detail=joint_loss(model,corpus,sequences,{'id':'fixture','first':0,'frames':200},torch.ones(40))
        self.assertTrue(detail['sequence_accepted']);self.assertEqual(detail['target_phone_count'],2)
        self.assertEqual(detail['source_interval_indices'],[1,2]);value.backward()
        self.assertGreater(float(model.sequence_blank.weight.grad.abs().sum()),0)
        self.assertGreater(float(model.ctc.weight.grad[0].abs().sum()),0)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_unsafe_sequence_preserves_dense_supervision_with_zero_blank_loss_gradient(self):
        model=PhoneSequenceAcoustic(12);corpus,sequences=self.fixture(ambiguous=True)
        value,detail=joint_loss(model,corpus,sequences,{'id':'fixture','first':0,'frames':200},torch.ones(40))
        self.assertFalse(detail['sequence_accepted']);self.assertEqual(detail['CTC_per_frame'],0.)
        value.backward();self.assertEqual(float(model.sequence_blank.weight.grad.abs().sum()),0.)
        self.assertGreater(float(model.ctc.weight.grad[0].abs().sum()),0.)

    def test_original_silence_has_empty_transcript_and_trains_sequence_blank(self):
        model=PhoneSequenceAcoustic(12);corpus,sequences=self.fixture(silence=True)
        value,detail=joint_loss(model,corpus,sequences,{'id':'fixture','first':0,'frames':200},torch.ones(40))
        self.assertTrue(detail['sequence_accepted']);self.assertEqual(detail['target_phone_count'],0)
        self.assertGreater(detail['CTC_per_frame'],0.);value.backward()
        self.assertLess(float(model.sequence_blank.bias.grad),0.)
        self.assertGreater(float(model.ctc.weight.grad[0].abs().sum()),0.)


if __name__=='__main__':unittest.main()
