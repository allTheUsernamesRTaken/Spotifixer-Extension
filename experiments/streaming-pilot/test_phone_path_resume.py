import copy
import unittest
import numpy as np
import torch
from phone_hmm_loss import dense_phone_path_loss
from train_phone_paths import INFERENCE_VALIDATION_TRAINER,validate_validation_fork


class PathResumeContracts(unittest.TestCase):
    def test_only_supported_validation_source_change_is_accepted(self):
        previous={'sources':{'train_phone_paths.py':INFERENCE_VALIDATION_TRAINER,'phone_hmm_loss.py':'unchanged'},
            'steps':2000,'dense_activity_anchor_weight':1,'class_weights':[1]*40}
        current=copy.deepcopy(previous);current['sources']['train_phone_paths.py']='new'
        current['validation_grad_mode']='no_grad'
        validate_validation_fork(previous,current,INFERENCE_VALIDATION_TRAINER)
        for key,value in (('steps',3000),('class_weights',[2]*40),('dense_activity_anchor_weight',0)):
            changed=copy.deepcopy(current);changed[key]=value
            with self.assertRaisesRegex(ValueError,'contract'):validate_validation_fork(previous,changed,INFERENCE_VALIDATION_TRAINER)
        with self.assertRaisesRegex(ValueError,'source'):validate_validation_fork(previous,current,'unknown')

    def test_training_first_then_validation_retains_values_and_finite_gradients(self):
        torch.set_num_threads(2);rng=np.random.default_rng(17)
        # A resumed process trains first; the JIT's cached differentiable graph
        # previously failed when subsequent validation made inference tensors.
        raw=torch.tensor(rng.normal(size=(80,40)),dtype=torch.float64)
        for _ in range(12):
            x=raw.clone().requires_grad_();loss=dense_phone_path_loss(x,[1,2,3]*5,[.8]*40,[1.]*40)
            loss.backward();self.assertTrue(torch.isfinite(x.grad).all())
        with torch.no_grad():
            for _ in range(12):
                observed=dense_phone_path_loss(raw,[1,2,3]*5,[.8]*40,[1.]*40)
                torch.testing.assert_close(observed,loss.detach(),atol=0,rtol=0)


if __name__=='__main__':unittest.main()
