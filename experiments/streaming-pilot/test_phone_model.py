"""Phone target dimensionality, received packet clock and fresh acoustic gradients."""
import unittest
import numpy as np
import torch
from phone_model import PhoneAcoustic,PhoneStream
from nus48e import CLASSES


class PhoneAcousticContracts(unittest.TestCase):
    def setUp(self):torch.set_num_threads(4)

    def test_arbitrary_packets_match_full_forward_without_future_samples(self):
        model=PhoneAcoustic(seed=8).eval();audio=np.random.default_rng(5).uniform(-.2,.2,17389).astype(np.float32)
        with torch.inference_mode():
            full,voice=model(torch.from_numpy(audio)[None]);changed=audio.copy();changed[8000:]=0
            prefix,_=model(torch.from_numpy(changed)[None])
        torch.testing.assert_close(full[:,:24],prefix[:,:24],atol=0,rtol=0)
        stream=PhoneStream(model);parts=[[],[],[]];left=0;index=0;widths=[1,198,2,320,3840,77]
        while left<len(audio):
            width=widths[index%len(widths)];packet=audio[left:left+width];result=stream.accept(packet)
            for retained,value in zip(parts,result):retained.append(value)
            self.assertEqual(result[0].shape[1],len(CLASSES))
            if len(result[2]):self.assertLessEqual(float(result[2][-1])+.0125,stream.received/16000+1e-9)
            left+=len(packet);index+=1
        actual=[torch.cat(values) for values in parts]
        torch.testing.assert_close(actual[0],full[0].log_softmax(-1),atol=2e-5,rtol=2e-5)
        torch.testing.assert_close(actual[1],voice[0].sigmoid(),atol=2e-5,rtol=2e-5)
        stream.reset();fresh=PhoneStream(model)
        for a,b in zip(stream.accept(audio[:3840]),fresh.accept(audio[:3840])):torch.testing.assert_close(a,b,atol=0,rtol=0)

    def test_human_phone_cross_entropy_reaches_fresh_encoder(self):
        model=PhoneAcoustic(seed=4);logits,_=model(torch.randn(1,16000)*.1)
        target=torch.arange(logits.shape[1])%len(CLASSES)
        loss=torch.nn.functional.cross_entropy(logits[0],target);loss.backward()
        for parameter in (model.features.input.weight,model.recurrent.weight_ih_l0,model.ctc.weight):
            self.assertIsNotNone(parameter.grad);self.assertTrue(torch.isfinite(parameter.grad).all());self.assertGreater(float(parameter.grad.abs().sum()),0)
        self.assertEqual(logits.shape[-1],40)


if __name__=='__main__':unittest.main()
