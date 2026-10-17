import unittest
import torch
from phone_activity_anchor import dense_activity_loss


class DenseActivityAnchorContracts(unittest.TestCase):
    def test_aggregated_posterior_BCE_and_direction_without_phone_identity_labels(self):
        logits=torch.randn(3,40,dtype=torch.float64,requires_grad=True);weights=torch.linspace(.3,2,40,dtype=torch.float64)
        target=torch.tensor([1.,0.,1.],dtype=torch.float64);known=torch.tensor([True,True,False])
        loss=dense_activity_loss(logits,target,known,weights)
        posterior=(logits-weights.log()).softmax(-1);expected=torch.nn.functional.binary_cross_entropy(1-posterior[known,0],target[known])
        torch.testing.assert_close(loss,expected)
        loss.backward()
        self.assertGreater(float(logits.grad[0,0]),0);self.assertTrue(bool((logits.grad[0,1:]<0).all()))
        self.assertLess(float(logits.grad[1,0]),0);self.assertTrue(bool((logits.grad[1,1:]>0).all()))
        self.assertEqual(float(logits.grad[2].abs().sum()),0)

    def test_unknown_frames_have_no_gradient_and_extreme_logits_stay_finite(self):
        logits=torch.full((2,40),-1000.);logits[:,0]=1000.;logits.requires_grad_()
        value=dense_activity_loss(logits,torch.ones(2),torch.tensor([True,False]),torch.ones(40))
        value.backward();self.assertTrue(torch.isfinite(value));self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(float(logits.grad[1].abs().sum()),0)
        empty=dense_activity_loss(logits,torch.ones(2),torch.zeros(2,dtype=torch.bool),torch.ones(40))
        self.assertEqual(float(empty.detach()),0)


if __name__=='__main__':unittest.main()
