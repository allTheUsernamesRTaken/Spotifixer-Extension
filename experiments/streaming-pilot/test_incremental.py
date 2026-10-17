"""Independent chunk/state, future-audio and training-gradient contracts."""
import copy
import unittest
from unittest.mock import patch
import numpy as np
import torch
from incremental_model import IncrementalAcoustic,IncrementalStream,detach_state,state_elements,supervised_chunk,SPEC,copy_frontend_kernels,initialize_blank_prior
from model import LABELS,PACKET,STRIDE,RECEPTIVE,lengths
from tracker import Tracker


class IncrementalContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        with patch('torch.load',side_effect=AssertionError('No weights may load')):
            cls.model=IncrementalAcoustic(seed=7).eval()

    def test_arbitrary_chunks_match_full_forward_and_gradients(self):
        reference=copy.deepcopy(self.model).train();chunked=copy.deepcopy(self.model).train()
        pcm=torch.randn(1,10537)*.1
        expected=reference(pcm)
        state=None;pieces=[[],[]];left=0
        for size in (1,17,301,383,7,3840,321,59,3600,2008):
            right=min(pcm.shape[-1],left+size)
            if right<=left:break
            logits,voice,state=chunked.forward_chunk(pcm[:,left:right],state)
            pieces[0].append(logits);pieces[1].append(voice);left=right
        self.assertEqual(left,pcm.shape[-1])
        actual=tuple(torch.cat(part,dim=1) for part in pieces)
        for a,b in zip(actual,expected):torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5)
        for outputs in (expected,actual): (outputs[0].square().mean()+outputs[1].square().mean()).backward()
        for (name,a),(_,b) in zip(reference.named_parameters(),chunked.named_parameters()):
            self.assertTrue(a.grad is not None and torch.isfinite(a.grad).all(),name)
            torch.testing.assert_close(a.grad,b.grad,atol=2e-6,rtol=2e-3,msg=name)

    def test_no_future_dependence_and_train_eval_same_function(self):
        pcm=torch.randn(1,15043)*.1;changed=pcm.clone();changed[:,9073:]*=-1
        with torch.no_grad():
            before=self.model(pcm);after=self.model(changed)
            count=max(0,(9073-400)//320+1)  # Independent physical 25ms/20ms grid.
            for a,b in zip(before,after):torch.testing.assert_close(a[:,:count],b[:,:count],atol=2e-6,rtol=2e-5)
            self.assertFalse(torch.equal(before[0],after[0]))
            self.model.train();training=self.model(pcm);self.model.eval()
            for a,b in zip(before,training):torch.testing.assert_close(a,b,atol=0,rtol=0)

    def test_clock_tail_memory_and_seek_reset(self):
        stream=IncrementalStream(self.model,right_context=.24)
        rng=np.random.default_rng(4);audio=rng.uniform(-.2,.2,PACKET*42).astype(np.float32)
        outputs=[[],[],[]]
        for left in range(0,len(audio),PACKET):
            result=stream.accept(audio[left:left+PACKET])
            for keep,values in zip(outputs,result):keep.append(values)
            if len(result[2]):self.assertLessEqual(float(result[2][-1])+.0125+.24,stream.received/16000+1e-9)
            self.assertLessEqual(stream.retained_elements,7000)
            if stream.state:
                for tail,(kernel,_) in zip(stream.state['tails'],SPEC):
                    self.assertLess(tail.shape[-1],kernel)
                    self.assertLessEqual(tail.untyped_storage().nbytes(),tail.numel()*tail.element_size())
        actual=[torch.cat(part) for part in outputs]
        with torch.no_grad():logits,voice=self.model(torch.from_numpy(audio)[None])
        count=len(actual[2]);torch.testing.assert_close(actual[0],logits[0,:count].log_softmax(-1),atol=2e-6,rtol=2e-5)
        torch.testing.assert_close(actual[1],voice[0,:count].sigmoid(),atol=2e-6,rtol=2e-5)
        np.testing.assert_allclose(np.diff(actual[2]),.02,atol=1e-12)
        # Seek and track changes must call this same reset contract.
        stream.reset();fresh=IncrementalStream(self.model,right_context=.24)
        for index in range(3):
            first=stream.accept(audio[index*PACKET:(index+1)*PACKET]);second=fresh.accept(audio[index*PACKET:(index+1)*PACKET])
            for a,b in zip(first,second):torch.testing.assert_close(a,b,atol=0,rtol=0)
        received=stream.received
        for bad in (torch.empty(0),torch.zeros(PACKET+1),torch.zeros(1,20),torch.tensor([float('nan')]),torch.tensor([1.1])):
            with self.assertRaises(ValueError):stream.accept(bad)
            self.assertEqual(stream.received,received)

    def test_priming_grid_and_detached_training_state(self):
        prefix=torch.randn(1,3200)*.1;pcm=torch.randn(1,8173)*.1
        with torch.no_grad():
            complete=self.model(torch.cat((prefix,pcm),dim=-1))
            primed=supervised_chunk(self.model,pcm,prefix)
        for a,b in zip(primed,complete):
            torch.testing.assert_close(a,b[:,10:],atol=2e-6,rtol=2e-5)
        self.assertEqual(primed[0].shape[1],int(lengths(torch.tensor(pcm.shape[-1]))))
        first=prefix.clone().requires_grad_();_,_,state=self.model.forward_chunk(first)
        detached=detach_state(state)
        self.assertEqual(state_elements(state),state_elements(detached))
        self.assertTrue(all(not tail.requires_grad for tail in detached['tails']))
        self.model.zero_grad();logits,voice,_=self.model.forward_chunk(pcm,detached)
        (logits.square().mean()+voice.square().mean()).backward()
        self.assertIsNone(first.grad);self.model.zero_grad()
        with self.assertRaises(ValueError):supervised_chunk(self.model,pcm,prefix[:,:-1])

    def test_acoustic_and_tracker_reset_together(self):
        stream=IncrementalStream(self.model,right_context=0)
        tracker=Tracker(['take me home','take me home','another line'])
        audio=np.random.default_rng(3).uniform(-.2,.2,PACKET*8).astype(np.float32)
        for left in range(0,len(audio),PACKET):
            probs,voice,times=stream.accept(audio[left:left+PACKET])
            tracker.accept(probs.numpy(),voice.numpy(),times.numpy(),stream.received/16000)
        self.assertTrue(tracker.history)
        stream.reset();tracker.reset(seeking=True)
        self.assertIsNone(stream.state);self.assertEqual(stream.received,0)
        self.assertFalse(tracker.history);self.assertEqual(tracker.endpoint,-1.)
        self.assertEqual(tracker.recoveries,0)
        fresh_stream=IncrementalStream(self.model,right_context=0)
        fresh_tracker=Tracker(tracker.lines);fresh_tracker.reset(seeking=True)
        for left in range(0,PACKET*3,PACKET):
            predictions=[]
            for acoustic,position in ((stream,tracker),(fresh_stream,fresh_tracker)):
                probs,voice,times=acoustic.accept(audio[left:left+PACKET])
                predictions.append(position.accept(probs.numpy(),voice.numpy(),times.numpy(),acoustic.received/16000))
            self.assertEqual(predictions[0],predictions[1])
            np.testing.assert_array_equal(tracker.graph.mass,fresh_tracker.graph.mass)

    def test_pretrained_control_changes_only_convolution_kernels(self):
        reference=copy.deepcopy(self.model)
        with torch.no_grad():
            for index,block in enumerate(reference.features):block.conv.weight.fill_(.001*(index+1))
        with patch('model.Acoustic',return_value=reference) as loader:
            control=IncrementalAcoustic(seed=7,initialization='pretrained')
        loader.assert_called_once_with('pretrained',7)
        for name,value in control.state_dict().items():
            if re_match_kernel(name):
                torch.testing.assert_close(value,reference.state_dict()[name])
                self.assertFalse(torch.equal(value,self.model.state_dict()[name]))
            else:torch.testing.assert_close(value,self.model.state_dict()[name],atol=0,rtol=0)
        with self.assertRaises(ValueError):copy_frontend_kernels(control.features,torch.nn.Conv1d(1,1,3))

    def test_blank_prior_changes_only_blank_intercept(self):
        model=copy.deepcopy(self.model);before={k:v.clone() for k,v in model.state_dict().items()}
        initialize_blank_prior(model,.9)
        self.assertAlmostEqual(float(model.ctc(torch.zeros(1,256)).softmax(-1)[0,0].detach()),.9,places=6)
        for name,value in model.state_dict().items():
            if name=='ctc.bias':torch.testing.assert_close(value[1:],before[name][1:])
            else:torch.testing.assert_close(value,before[name],atol=0,rtol=0)
        self.assertTrue(model.ctc.bias.requires_grad)
        for bad in (0,1,-1,float('nan')):
            with self.assertRaises(ValueError):initialize_blank_prior(model,bad)


def re_match_kernel(name):
    return name.startswith('features.') and name.endswith('.conv.weight')


if __name__=='__main__':unittest.main()
