import unittest
import numpy as np
import torch
from phone_hmm_loss import dense_phone_path_loss,safe_logsumexp


def enumerate_probability(probabilities,tokens,stay):
    # Independent scalar enumeration, not runtime graph implementation.
    labels=[0]
    for token in tokens:labels.extend((token,0))
    paths=[(0,1.)]
    for row in probabilities:
        following=[]
        for state,probability in paths:
            if state==len(labels)-1:choices=[(state,1.)]
            elif state%2==0:choices=[(state,stay[0]),(state+1,1-stay[0])]
            elif state==len(labels)-2:choices=[(state,stay[labels[state]]),(state+1,1-stay[labels[state]])]
            else:choices=[(state,stay[labels[state]]),(state+1,(1-stay[labels[state]])*.15),(state+2,(1-stay[labels[state]])*.85)]
            following.extend((target,probability*transition*row[labels[target]]) for target,transition in choices)
        paths=following
    return sum(probability for state,probability in paths if state>=len(labels)-2)


class DensePathLossContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_independent_complete_path_enumeration_and_gradient(self):
        rng=np.random.default_rng(19);raw=rng.normal(size=(4,40));stay=np.linspace(.6,.9,40);weights=np.linspace(.4,2.,40)
        scores=raw-np.log(weights);probs=np.exp(scores-np.logaddexp.reduce(scores,axis=1,keepdims=True))
        for tokens in ([1],[1,1],[1,2]):
            logits=torch.tensor(raw,dtype=torch.float64,requires_grad=True)
            loss=dense_phone_path_loss(logits,tokens,stay,weights)
            expected=-np.log(enumerate_probability(probs,tokens,stay))/4
            self.assertAlmostEqual(float(loss.detach()),expected,places=12)
            loss.backward();self.assertTrue(torch.isfinite(logits.grad).all())
        logits=torch.tensor(raw,dtype=torch.float64,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda x:dense_phone_path_loss(x,[1,1],stay,weights),(logits,),fast_mode=True))

    def test_no_fake_unreachable_paths_or_nan_gradients(self):
        x=torch.tensor([[-float('inf'),0.],[-float('inf'),-1.]],requires_grad=True)
        result=safe_logsumexp(x);self.assertTrue(torch.isneginf(result[0]));result[1].backward()
        self.assertTrue(torch.isfinite(x.grad).all());self.assertEqual(float(x.grad[:,0].sum()),0.)
        with self.assertRaises(ValueError):dense_phone_path_loss(torch.zeros(1,40),[1,2],[.8]*40,[1.]*40)

    def test_dense_repeated_sound_and_annotated_silence_are_not_CTC(self):
        logits=torch.full((6,40),-8.);logits[:,3]=8.
        same=dense_phone_path_loss(logits,[3,3],[.8]*40,[1.]*40)
        wrong=dense_phone_path_loss(logits,[4,4],[.8]*40,[1.]*40)
        self.assertLess(float(same),float(wrong)-5)
        gap=dense_phone_path_loss(logits,[],[.8]*40,[1.]*40)
        silence=logits.clone();silence[:,3]=-8;silence[:,0]=8
        good=dense_phone_path_loss(silence,[],[.8]*40,[1.]*40)
        torch.testing.assert_close(gap,-logits.log_softmax(-1)[:,0].mean())
        self.assertLess(float(good),float(gap)-5)


if __name__=='__main__':unittest.main()
