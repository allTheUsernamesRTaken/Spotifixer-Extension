"""Actual cached speech encoder and received-frame frontend contract checks.

Requires locally prepared official assets. No download, GPU or test corpus.
"""
import json
import unittest
import numpy as np
import torch
import torchaudio
from data import HERE
from emformer_model import EmformerAcoustic,EmformerStream,SpeechFeatures
from stream_session import StreamSession


class EmformerContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4);cls.model=EmformerAcoustic(seed=5).eval()

    def test_frontend_matches_official_spectrum_and_arbitrary_packets(self):
        waveform=torch.randn(1,16000)*.1
        actual=self.model.features(waveform)
        reference=torchaudio.transforms.MelSpectrogram(sample_rate=16000,n_fft=400,n_mels=80,hop_length=160)(waveform).transpose(1,2)
        power=reference*(32767.**2)
        transformed=torch.where(power>torch.e,power.clamp_min(torch.e).log(),power/torch.e)
        expected=(transformed-self.model.features.mean)*self.model.features.invstddev
        torch.testing.assert_close(actual,expected[:,:actual.shape[1]],atol=2e-5,rtol=2e-5)
        for widths in ([1,198,1,1,320,17,3840,777],[3840]):
            outputs=[];tail=None;started=False;offset=0;index=0
            while offset<waveform.shape[1]:
                width=widths[index%len(widths)];piece=waveform[:,offset:offset+width]
                values,tail,started=self.model.features.chunk(piece,tail,started)
                outputs.append(values);offset+=piece.shape[1];index+=1
                self.assertLessEqual(tail.numel(),399)
            torch.testing.assert_close(torch.cat(outputs,dim=1),actual,atol=2e-5,rtol=2e-5)

    def test_encoder_parallel_and_cached_blocks_have_matching_outputs_and_gradients(self):
        features=torch.randn(1,16*3+4,80)
        with torch.no_grad():
            parallel,_=self.model.encoder(features,torch.tensor([features.shape[1]]))
            outputs=[];state=None
            for left in range(0,16*3,16):
                values,_,state=self.model.encoder.infer(features[:,left:left+20],torch.tensor([20]),state)
                outputs.append(values)
            changed=features.clone();changed[:,20:]=torch.randn_like(changed[:,20:])
            counterfactual,_=self.model.encoder(changed,torch.tensor([features.shape[1]]))
        torch.testing.assert_close(parallel[:,:4],counterfactual[:,:4],atol=2e-5,rtol=2e-5)
        torch.testing.assert_close(torch.cat(outputs,dim=1),parallel,atol=2e-5,rtol=2e-5)
        self.model.train();self.model.zero_grad()
        with torch.no_grad():training,_=self.model.encoder(features,torch.tensor([features.shape[1]]))
        torch.testing.assert_close(training,parallel,atol=0,rtol=0)
        logits,voice,_=self.model.encode_block(features[:,:20])
        (logits.square().mean()+voice.square().mean()).backward()
        for parameter in (self.model.encoder.input_linear.weight,self.model.ctc.weight,self.model.voice.weight):
            self.assertIsNotNone(parameter.grad);self.assertTrue(torch.isfinite(parameter.grad).all())
        self.model.zero_grad();self.model.eval()

    def test_packet_invariance_future_exclusion_bounded_state_and_reset(self):
        audio=np.random.default_rng(8).uniform(-.2,.2,20000).astype(np.float32)
        results=[]
        for widths in ([3840],[17,198,2,320,2048,333]):
            stream=EmformerStream(self.model);parts=[[],[],[]];left=index=0
            while left<len(audio):
                width=widths[index%len(widths)];packet=audio[left:left+width]
                output=stream.accept(packet)
                for keep,value in zip(parts,output):keep.append(value)
                if len(output[2]):self.assertLessEqual(float(output[2][-1])+.0675,stream.received/16000+1e-9)
                self.assertLess(stream.retained_elements,700000)
                left+=len(packet);index+=1
            results.append([torch.cat(values) for values in parts])
            stream.reset();fresh=EmformerStream(self.model)
            for actual,expected in zip(stream.accept(audio[:3840]),fresh.accept(audio[:3840])):
                torch.testing.assert_close(actual,expected,atol=0,rtol=0)
        for actual,expected in zip(*results):torch.testing.assert_close(actual,expected,atol=3e-5,rtol=3e-5)
        with torch.no_grad():parallel,activity=self.model(torch.from_numpy(audio)[None])
        torch.testing.assert_close(results[0][0],parallel[0].log_softmax(-1),atol=3e-5,rtol=3e-5)
        torch.testing.assert_close(results[0][1],activity[0].sigmoid(),atol=3e-5,rtol=3e-5)
        stream=EmformerStream(self.model);first=stream.accept(audio[:3840])
        reference=[value.clone() for value in first];stream.accept(np.zeros(3840,dtype=np.float32))
        for actual,expected in zip(first,reference):torch.testing.assert_close(actual,expected,atol=0,rtol=0)
        self.assertGreater(len(first[2]),0)

    def test_session_seek_uses_encoder_frame_clock_without_old_state(self):
        session=StreamSession(self.model,['same line','same line','different'],'emformer-check',stream_factory=EmformerStream)
        packet=np.random.default_rng(4).integers(-2000,2000,3840,dtype=np.int16).astype('<i2').tobytes()
        for index in range(4):session.accept(packet,index,(index+1)*.24)
        session.control('seek',30.)
        self.assertIsNone(session.stream.state);self.assertFalse(session.tracker.history)
        result=session.accept(packet,4,30.24)
        self.assertAlmostEqual(result['prediction']['latest_acoustic_time'],30.135)
        self.assertAlmostEqual(result['prediction']['audio_endpoint'],30.24)
        self.assertEqual(result['generation'],2)
        self.assertIsNone(result['timings'])

    def test_parallel_cached_equivalence_beyond_training_prime_and_cache_fill(self):
        # Earlier tests ended near the left-cache horizon. Exercise80blocks
        # (12.8s), beyond the eight-second training prime, without resetting.
        features=torch.randn(1,16*80+4,80)
        with torch.inference_mode():
            parallel,_=self.model.encoder(features,torch.tensor([features.shape[1]]))
            state=None;outputs=[]
            for left in range(0,16*80,16):
                values,_,state=self.model.encoder.infer(features[:,left:left+20],torch.tensor([20]),state)
                outputs.append(values)
                self.assertLess(sum(t.numel() for layer in state for t in layer),700000)
        torch.testing.assert_close(torch.cat(outputs,dim=1),parallel,atol=3e-5,rtol=3e-5)


if __name__=='__main__':unittest.main()
