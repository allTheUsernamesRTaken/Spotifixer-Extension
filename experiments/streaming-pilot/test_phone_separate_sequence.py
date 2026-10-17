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
from phone_sequence import PhoneSequenceAcoustic,sequence_supervised_chunk
from phone_separate_sequence import SeparatePhoneSequenceAcoustic
from export_phone_sequence import dense_checkpoint
from data import HERE,atomic_json,sha256
from replay_phone import replay
from test_phone_alignment import statistics


class SeparateSequenceContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_same_initial_parent_outputs_and_rng_without_external_weights(self):
        parent=PhoneAcoustic(3);shared=PhoneSequenceAcoustic(3);rng=torch.get_rng_state()
        separate=SeparatePhoneSequenceAcoustic(3);self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        shared.initialize_parent(parent.state_dict(),.93);separate.initialize_parent(parent.state_dict(),.93)
        self.assertTrue(torch.equal(shared.ctc.weight[1:],separate.sequence_sounds.weight))
        self.assertTrue(torch.equal(shared.sequence_blank.weight,separate.sequence_blank.weight))
        pcm=torch.randn(1,15001)*.04
        with torch.no_grad():a=shared.forward_sequence_chunk(pcm);b=separate.forward_sequence_chunk(pcm)
        torch.testing.assert_close(a[0],b[0],atol=0,rtol=0);torch.testing.assert_close(a[1],b[1],atol=2e-6,rtol=1e-5)

    def test_ctc_updates_its_sound_projection_without_direct_dense_head_gradient(self):
        model=SeparatePhoneSequenceAcoustic(4)
        _,sequence,_=sequence_supervised_chunk(model,torch.randn(1,3280)*.03)
        loss=torch.nn.functional.ctc_loss(sequence.log_softmax(-1).transpose(0,1),torch.tensor([1,1,2]),[10],[3])
        loss.backward();self.assertIsNone(model.ctc.weight.grad)
        self.assertGreater(float(model.sequence_sounds.weight.grad.abs().sum()),0)
        self.assertGreater(float(model.sequence_blank.weight.grad.abs().sum()),0)
        self.assertGreater(float(model.features.input.weight.grad.abs().sum()),0)

    def test_independent_head_packet_future_reset_and_dense_export(self):
        parent=PhoneAcoustic(7);model=SeparatePhoneSequenceAcoustic(7).eval();model.initialize_parent(parent.state_dict(),.93)
        pcm=torch.randn(1,15001)*.04
        with torch.no_grad():
            dense,sequence,voice,_=model.forward_sequence_chunk(pcm);state=None;parts=[]
            for packet in pcm.split(997,dim=-1):
                _,logits,_,state=model.forward_sequence_chunk(packet,state);parts.append(logits)
            torch.testing.assert_close(torch.cat(parts,1),sequence,atol=3e-6,rtol=1e-5)
            prefix=model.forward_sequence_chunk(pcm[:,:7001])[1]
            torch.testing.assert_close(prefix,sequence[:,:prefix.shape[1]],atol=3e-6,rtol=1e-5)
        contract={'architecture':'mel_phone_frame_ce_independent_sequence','parent_contract':{'architecture':'mel_phone_frame_ce'}}
        export=dense_checkpoint({'model':model.state_dict(),'step':300,'contract':contract},'frozen')
        loaded=PhoneAcoustic(7).eval();loaded.load_state_dict(export['model'])
        with torch.no_grad():actual,av=loaded(pcm)
        torch.testing.assert_close(actual,dense,atol=0,rtol=0);torch.testing.assert_close(av,voice,atol=0,rtol=0)

    def test_actual_replay_loads_independent_head_and_records_display_policy(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);audio=root/'audio.wav'
            with wave.open(str(audio),'wb') as handle:
                handle.setnchannels(1);handle.setsampwidth(2);handle.setframerate(16000)
                handle.writeframes(np.zeros(4444,dtype='<i2').tobytes())
            lyrics=root/'lyrics.txt';lyrics.write_text('same day\n')
            stats={**statistics(),'prepared_manifest_sha256':'fixture','audit_sha256':'fixture','class_counts':[1]*40}
            atomic_json(root/'stats.json',stats)
            base={'prepared_manifest_sha256':'fixture','activity_audit_sha256':'fixture','class_counts':[1]*40,'class_weights':[1.]*40}
            contract={'architecture':'mel_phone_frame_ce_independent_sequence','sequence_output0':'separate_learned_CTC_blank','parent_contract':base,
                'sources':{name:sha256(HERE/name) for name in ('phone_sequence.py','phone_separate_sequence.py','phone_model.py','nus48e.py','mel_model.py','incremental_model.py','model.py')}}
            model=SeparatePhoneSequenceAcoustic(7)
            with torch.no_grad():model.sequence_blank.weight.zero_();model.sequence_blank.bias.fill_(40.);model.sequence_sounds.bias.fill_(-20.)
            checkpoint=root/'checkpoint.pt';torch.save({'step':0,'contract':contract,'model':model.state_dict()},checkpoint)
            args=Namespace(audio=audio,lyrics=lyrics,checkpoint=checkpoint,statistics=root/'stats.json',output=root/'replay',
                deadline=time()+30,device='cpu',max_seconds=None,save_emissions=True,sequence_output=True,ctc_end_blank_line='previous_line')
            replay(args,dictionary={'same':[['S','EY1','M']],'day':[['D','EY1']]})
            result=json.loads((args.output/'run.json').read_text())
            self.assertEqual(result['architecture'],'mel_phone_sequence_ctc');self.assertEqual(result['ctc_end_blank_line'],'previous_line')
            self.assertEqual(result['source_sha256']['phone_separate_sequence.py'],sha256(HERE/'phone_separate_sequence.py'))
            with np.load(args.output/'emissions.npz') as saved:self.assertTrue(bool((np.exp(saved['log_probs'][:,0])>.999).all()))
