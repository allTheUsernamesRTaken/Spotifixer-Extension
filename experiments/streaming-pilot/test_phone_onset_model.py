import itertools
import unittest
from argparse import Namespace
import json
from pathlib import Path
import tempfile
from time import time
import wave
import numpy as np
import torch
from phone_model import PhoneAcoustic
from phone_onset_model import PhoneOnsetAcoustic,PhoneOnsetEventAcoustic,PhoneOnsetEventStream,event_log_probs,supervised_onsets
from phone_event_runtime import PhoneEventGraph,PhoneEventTracker,PhoneEventStream
from data import HERE,atomic_json,sha256
from replay_phone import replay
from retrack_phone import retrack
from test_phone_alignment import statistics


class PhoneOnsetContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_original_parent_dense_outputs_and_new_onset_gradients(self):
        parent=PhoneAcoustic(5);model=PhoneOnsetAcoustic(5);model.initialize_parent(parent.state_dict())
        pcm=torch.randn(1,15001)*.03
        with torch.no_grad():
            original,oldvoice=parent(pcm);dense,onset,voice,_=model.forward_onset_chunk(pcm)
        torch.testing.assert_close(original,dense,atol=0,rtol=0);torch.testing.assert_close(voice,oldvoice,atol=0,rtol=0)
        _,onset,_=supervised_onsets(model,pcm,torch.randn(1,3200)*.03)
        target=torch.zeros_like(onset);target[:,::10]=1.
        loss=torch.nn.functional.binary_cross_entropy_with_logits(onset,target,pos_weight=torch.tensor(12.))
        loss.backward();self.assertGreater(float(model.onset.weight.grad.abs().sum()),0)
        self.assertGreater(float(model.features.input.weight.grad.abs().sum()),0)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_event_prior_correction_and_no_onset_are_distinct_from_dense_silence(self):
        dense=torch.zeros(1,4,40);onset=torch.zeros(1,4)
        values=event_log_probs(dense,onset,[1.]*40,12.).exp()
        torch.testing.assert_close(values.sum(-1),torch.ones(1,4))
        torch.testing.assert_close(values[...,0],torch.full((1,4),12/13))
        changed=dense.clone();changed[...,0]=100.
        torch.testing.assert_close(event_log_probs(changed,onset,[1.]*40,12.).exp(),values,atol=0,rtol=0)

    def test_cached_difference_feature_has_no_packet_future_or_reset_dependency(self):
        model=PhoneOnsetEventAcoustic([1.]*40,12.,5).eval()
        pcm=np.random.default_rng(5).normal(0,.02,16013).astype(np.float32)
        def run(values,size):
            stream=PhoneEventStream(model);parts=[];times=[];evidence=[]
            for first in range(0,len(values),size):
                p,v,t=stream.accept(values[first:first+size]);parts.append(p);times.append(t);evidence.append(stream.last_dense_log_probs)
            return torch.cat(parts),torch.cat(times),torch.cat(evidence)
        a,at,ad=run(pcm,3840);b,bt,bd=run(pcm,997)
        torch.testing.assert_close(a,b,atol=3e-5,rtol=3e-5);torch.testing.assert_close(at,bt,atol=0,rtol=0)
        torch.testing.assert_close(ad,bd,atol=3e-5,rtol=3e-5)
        prefix,pt,pd=run(pcm[:9000],997);torch.testing.assert_close(prefix,a[:len(prefix)],atol=3e-5,rtol=3e-5)
        torch.testing.assert_close(pd,ad[:len(pd)],atol=3e-5,rtol=3e-5)
        self.assertLessEqual(float(pt[-1])+.0125,9000/16000)
        stream=PhoneEventStream(model);stream.accept(pcm[:3840]);stream.reset()
        reset,_,rt=stream.accept(pcm[:997]);fresh,_,ft=PhoneEventStream(model).accept(pcm[:997])
        torch.testing.assert_close(reset,fresh,atol=0,rtol=0);torch.testing.assert_close(rt,ft,atol=0,rtol=0)

    def test_event_graph_equals_independent_path_enumeration_including_repeats(self):
        lp=torch.tensor(np.random.default_rng(9).normal(size=(4,40)),dtype=torch.float64).log_softmax(-1).numpy()
        tokens=[1,1,2];graph=PhoneEventGraph(tokens,[0,0,1],2)
        for row in lp:graph.step(row)
        expected=np.zeros(4)
        for decisions in itertools.product((0,1),repeat=4):
            position=0;probability=1.
            for frame,emit in enumerate(decisions):
                if emit:
                    if position==len(tokens):probability=0.;break
                    label=tokens[position];position+=1
                else:label=0
                probability*=np.exp(lp[frame,label])
            expected[position]+=probability
        np.testing.assert_allclose(np.exp(graph.mass+graph.score),expected,atol=1e-15,rtol=1e-12)
        repeated=PhoneEventGraph([1,1],[0,0],1)
        for row in lp[:2]:repeated.step(row)
        self.assertTrue(np.isfinite(repeated.mass[-1]))  # No CTC repeat-collapse blank requirement.

    def test_seeking_repeated_sections_stays_ambiguous_and_silence_gates_display(self):
        tracker=PhoneEventTracker([1,2,1,2],[0,0,1,1],2);tracker.reset(seeking=True)
        values=np.full((100,40),-20.);values[:,0]=0.;values-=np.logaddexp.reduce(values,axis=1,keepdims=True)
        result=tracker.accept(values,np.zeros(100),np.arange(100)*.02+.0125,2.02)
        self.assertIsNone(result['line_index']);self.assertFalse(tracker.localized)
        self.assertFalse(result['display_gates']['recent_voice'])
        self.assertNotIn('rolling_match_log_ratio',result)

    def test_dense_ongoing_phone_supports_long_sung_tail_then_voice_ends_display(self):
        def distribution(labels):
            values=np.full((len(labels),40),-20.);values[np.arange(len(labels)),labels]=0.
            return values-np.logaddexp.reduce(values,axis=1,keepdims=True)
        tracker=PhoneEventTracker([1],[0],1)
        events=distribution([1]+[0]*124);dense=distribution([1]*125);original=dense.copy()
        result=tracker.accept(events,np.ones(125),np.arange(125)*.02+.0125,2.5,dense)
        self.assertEqual(result['line_index'],0);self.assertTrue(result['display_gates']['recent_phone'])
        np.testing.assert_array_equal(dense,original)
        result=tracker.accept(distribution([0]*30),np.zeros(30),np.arange(125,155)*.02+.0125,3.1,distribution([0]*30))
        self.assertIsNone(result['line_index']);self.assertFalse(result['display_gates']['recent_voice'])
        tracker.reset(seeking=True);self.assertEqual(tracker.last_dense_match,-1e6)

    def test_actual_event_replay_preserves_typed_no_onset_and_rejects_dense_retracking(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);audio=root/'audio.wav'
            with wave.open(str(audio),'wb') as handle:
                handle.setnchannels(1);handle.setsampwidth(2);handle.setframerate(16000)
                handle.writeframes(np.zeros(4444,dtype='<i2').tobytes())
            lyrics=root/'lyrics.txt';lyrics.write_text('same day\n')
            stats={**statistics(),'prepared_manifest_sha256':'fixture','audit_sha256':'fixture','class_counts':[1]*40};atomic_json(root/'stats.json',stats)
            base={'prepared_manifest_sha256':'fixture','activity_audit_sha256':'fixture','class_counts':[1]*40,'class_weights':[1.]*40}
            contract={'architecture':'mel_phone_frame_onset_events','event_output0':'no_new_phone_onset_NOT_silence_NOT_CTC_repeat_blank',
                'parent_contract':base,'onset_statistics':{'positive_weight':12.},
                'sources':{name:sha256(HERE/name) for name in ('phone_onset_model.py','phone_model.py','nus48e.py','mel_model.py','incremental_model.py','model.py')}}
            model=PhoneOnsetAcoustic(7)
            with torch.no_grad():model.onset.weight.zero_();model.onset.bias.fill_(-40.);model.ctc.bias[0]=-40.
            checkpoint=root/'checkpoint.pt';torch.save({'step':0,'contract':contract,'model':model.state_dict()},checkpoint)
            args=Namespace(audio=audio,lyrics=lyrics,checkpoint=checkpoint,statistics=root/'stats.json',output=root/'replay',
                deadline=time()+30,device='cpu',max_seconds=None,save_emissions=True,event_output=True)
            replay(args,dictionary={'same':[['S','EY1','M']],'day':[['D','EY1']]})
            result=json.loads((args.output/'run.json').read_text());self.assertEqual(result['architecture'],'mel_phone_onset_events')
            self.assertEqual(result['source_sha256']['phone_onset_model.py'],sha256(HERE/'phone_onset_model.py'))
            with np.load(args.output/'emissions.npz') as saved:
                self.assertTrue(bool((np.exp(saved['log_probs'][:,0])>.999).all()))
                self.assertEqual(saved['dense_log_probs'].shape,saved['log_probs'].shape)
            with self.assertRaisesRegex(ValueError,'phone-onset'):
                retrack(Namespace(replay=args.output,output=root/'invalid',deadline=time()+30,null_gate=False))
            self.assertFalse((root/'invalid').exists())


if __name__=='__main__':unittest.main()
