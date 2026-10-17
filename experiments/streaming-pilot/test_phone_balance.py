import unittest
import numpy as np
import torch
from phone_sequence import PhoneSequenceAcoustic
from train_phone_sequence import mixture_loss
from continue_phone_sequence import balanced_mixture_loss


class PhoneBalanceContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_unit_weight_has_identical_loss_and_all_parameter_gradients(self):
        pcm=np.random.default_rng(32).normal(0,.03,3280).astype(np.float32)
        class Corpus:
            def audio(self,identity):return pcm
            def example(self,record):
                return pcm,np.array(record['targets']),np.r_[np.ones(5),np.zeros(5)].astype(np.float32),np.ones(10,dtype=bool)
        for target in ([],[3,3,7]):
            model=PhoneSequenceAcoustic();record={'id':'train','left':0,'right':3280,'targets':target}
            old,_=mixture_loss(model,Corpus(),record,'cpu')
            params=list(model.parameters());reference=torch.autograd.grad(old,params)
            new,_=balanced_mixture_loss(model,Corpus(),record,1.,'cpu')
            gradients=torch.autograd.grad(new,params)
            torch.testing.assert_close(new,old,atol=0,rtol=0)
            for actual,expected in zip(gradients,reference):torch.testing.assert_close(actual,expected,atol=0,rtol=0)

    def test_weight_changes_sequence_gradient_but_preserves_weak_activity_gradient(self):
        pcm=np.random.default_rng(34).normal(0,.03,3280).astype(np.float32)
        class Corpus:
            def audio(self,identity):return pcm
            def example(self,record):return pcm,np.array([3,7]),np.ones(10,dtype=np.float32),np.ones(10,dtype=bool)
        model=PhoneSequenceAcoustic();record={'id':'train','left':0,'right':3280,'targets':[3,7]}
        one,_=balanced_mixture_loss(model,Corpus(),record,1.,'cpu')
        blank1,voice1=torch.autograd.grad(one,[model.sequence_blank.bias,model.voice.bias])
        four,_=balanced_mixture_loss(model,Corpus(),record,4.,'cpu')
        blank4,voice4=torch.autograd.grad(four,[model.sequence_blank.bias,model.voice.bias])
        torch.testing.assert_close(blank4,blank1*4,atol=0,rtol=0)
        torch.testing.assert_close(voice4,voice1,atol=0,rtol=0)


if __name__=='__main__':unittest.main()
