"""Independent spectral, gradient, packet, causality and reset properties."""
import copy
import unittest
from unittest.mock import patch
import numpy as np
import torch
from mel_model import MelAcoustic
from incremental_model import IncrementalStream,supervised_chunk
from model import PACKET


class MelContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        with patch('torch.load',side_effect=AssertionError('No learned assets for scratch')):
            cls.model=MelAcoustic(seed=5).eval()

    def test_chunk_outputs_and_gradients_match_whole_received_audio(self):
        whole=copy.deepcopy(self.model).train();chunked=copy.deepcopy(self.model).train()
        pcm=torch.randn(1,8117)*.08;expected=whole(pcm);state=None;parts=[[],[]];left=0
        for width in (1,17,380,123,3819,120,3657):
            right=min(pcm.shape[-1],left+width)
            logits,voice,state=chunked.forward_chunk(pcm[:,left:right],state)
            parts[0].append(logits);parts[1].append(voice);left=right
        self.assertEqual(left,pcm.shape[-1])
        actual=tuple(torch.cat(part,1) for part in parts)
        for a,b in zip(actual,expected):torch.testing.assert_close(a,b,atol=3e-6,rtol=3e-5)
        for outputs in (expected,actual):(outputs[0].square().mean()+outputs[1].square().mean()).backward()
        for (name,a),(_,b) in zip(whole.named_parameters(),chunked.named_parameters()):
            self.assertTrue(a.grad is not None and torch.isfinite(a.grad).all(),name)
            torch.testing.assert_close(a.grad,b.grad,atol=2e-6,rtol=2e-3,msg=name)

    def test_fixed_spectrum_follows_frequency_and_preserves_energy(self):
        t=torch.arange(400)/16000
        with torch.no_grad():
            tones=torch.stack((torch.sin(t*2*np.pi*300),torch.sin(t*2*np.pi*3000)))
            features=self.model.features.spectral(tones)
            quiet=self.model.features.spectral(tones*.1)
            self.assertLess(int(features[0,:80].argmax()),int(features[1,:80].argmax()))
            self.assertTrue(torch.all(features[:,-1]>quiet[:,-1]+.8))
            self.assertTrue(torch.isfinite(self.model.features.spectral(torch.zeros_like(tones))).all())

    def test_future_exclusion_training_function_and_primed_frame_grid(self):
        pcm=torch.randn(1,10373)*.1;altered=pcm.clone();altered[:,7103:]*=-1
        with torch.no_grad():
            before=self.model(pcm);after=self.model(altered)
            independent_count=(7103-400)//320+1
            for a,b in zip(before,after):torch.testing.assert_close(a[:,:independent_count],b[:,:independent_count],atol=0,rtol=0)
            self.assertFalse(torch.equal(before[0],after[0]))
            self.model.train();training=self.model(pcm);self.model.eval()
            for a,b in zip(before,training):torch.testing.assert_close(a,b,atol=0,rtol=0)
            prefix=pcm[:,:3200];crop=pcm[:,3200:];primed=supervised_chunk(self.model,crop,prefix)
            for a,b in zip(primed,before):torch.testing.assert_close(a,b[:,10:],atol=3e-6,rtol=3e-5)

    def test_bounded_state_and_reset_accept_partial_tail(self):
        stream=IncrementalStream(self.model,right_context=0);fresh=IncrementalStream(self.model,right_context=0)
        audio=np.random.default_rng(9).uniform(-.1,.1,PACKET*20+131).astype(np.float32)
        times=[]
        for left in range(0,len(audio),PACKET):
            result=stream.accept(audio[left:left+PACKET]);times.extend(result[2].tolist())
            self.assertLessEqual(stream.retained_elements,10000)
            if stream.state:
                for tail in stream.state['tails']:
                    self.assertLessEqual(tail.untyped_storage().nbytes(),tail.numel()*tail.element_size())
        np.testing.assert_allclose(np.diff(times),.02,atol=1e-12)
        stream.reset()
        for a,b in zip(stream.accept(audio[:PACKET]),fresh.accept(audio[:PACKET])):
            torch.testing.assert_close(a,b,atol=0,rtol=0)


if __name__=='__main__':unittest.main()
