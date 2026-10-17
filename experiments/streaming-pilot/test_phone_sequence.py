import unittest
import numpy as np
import torch
from phone_model import PhoneAcoustic
from phone_sequence import PhoneSequenceAcoustic,sequence_supervised_chunk
from phone_sequence_corpus import phone_rows
from incremental_model import supervised_chunk
from nus48e import CLASSES
from export_phone_sequence import dense_checkpoint
from train_phone_sequence import mixture_loss,canonical_contract,validate_repair_fork


class PhoneSequenceContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_parent_and_chunk_clock_and_future_exclusion(self):
        parent=PhoneAcoustic().eval();model=PhoneSequenceAcoustic().eval()
        model.initialize_parent(parent.state_dict(),.8)
        torch.manual_seed(90);pcm=torch.randn(1,15001)*.04
        with torch.inference_mode():
            old,oldvoice=parent(pcm);dense,sequence,voice,_=model.forward_sequence_chunk(pcm)
            torch.testing.assert_close(dense,old,atol=0,rtol=0)
            torch.testing.assert_close(voice,oldvoice,atol=0,rtol=0)
            torch.testing.assert_close(sequence[...,1:],dense[...,1:],atol=0,rtol=0)
            state=None;parts=[];sequences=[]
            for chunk in pcm.split(997,dim=-1):
                d,s,v,state=model.forward_sequence_chunk(chunk,state);parts.append(d);sequences.append(s)
            torch.testing.assert_close(torch.cat(parts,1),dense,atol=2e-6,rtol=1e-5)
            torch.testing.assert_close(torch.cat(sequences,1),sequence,atol=2e-6,rtol=1e-5)
            short=model.forward_sequence_chunk(pcm[:,:7001])[0]
            torch.testing.assert_close(short,dense[:,:short.shape[1]],atol=2e-6,rtol=1e-5)
            _,newseq,_,_=model.forward_sequence_chunk(pcm[:,:100])
            self.assertEqual(newseq.shape,(1,0,40))
        # Changing the sequence blank never changes dense silence or any sound.
        with torch.no_grad():model.sequence_blank.bias.add_(10)
        with torch.inference_mode():d,s,_,_=model.forward_sequence_chunk(pcm)
        torch.testing.assert_close(d,dense,atol=0,rtol=0)
        torch.testing.assert_close(s[...,0],sequence[...,0]+10)

    def test_priming_and_ctc_gradients_are_separate_from_dense_silence(self):
        model=PhoneSequenceAcoustic();pcm=torch.randn(1,3280)*.03;prefix=torch.randn(1,3200)*.03
        d,s,v=sequence_supervised_chunk(model,pcm,prefix)
        old,activity=supervised_chunk(model,pcm,prefix)
        self.assertEqual(d.shape,(1,10,40));torch.testing.assert_close(d,old);torch.testing.assert_close(v,activity)
        target=torch.tensor([1,1,2])
        loss=torch.nn.functional.ctc_loss(s.log_softmax(-1).transpose(0,1),target,[10],[3],zero_infinity=False)
        loss.backward();self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(model.sequence_blank.weight.grad.abs().sum()),0)
        self.assertEqual(float(model.ctc.weight.grad[0].abs().sum()),0)
        self.assertGreater(float(model.ctc.weight.grad[1:].abs().sum()),0)
        self.assertGreater(float(model.features.input.weight.grad.abs().sum()),0)

    def test_no_invented_times_or_silent_numeric_drop_and_adjacent_repeat(self):
        base={'id':'fixture','line':1,'left':0,'right':16000,'text':'at at','targets':[99],'label_status':'author_section'}
        rows,rejected=phone_rows([base,{**base,'line':2,'text':'2 at'},{**base,'line':3,'text':'','targets':[]}],{'at':[['AE1','T']]})
        self.assertEqual(rows[0]['targets'],[CLASSES.index('AE'),CLASSES.index('T')]*2)
        self.assertEqual(rows[1]['targets'],[]);self.assertEqual(len(rejected['unsupported_text']),1)
        self.assertEqual((rows[0]['left'],rows[0]['right']),(0,16000))
        # A repeated phone needs an intervening blank, so two frames cannot fit.
        rows,rejected=phone_rows([{**base,'text':'a a','right':720}],{'a':[['AH0']]})
        self.assertEqual(rows,[]);self.assertEqual(len(rejected['CTC_infeasible']),1)

    def test_export_preserves_adapted_dense_tensors_and_stage_provenance(self):
        model=PhoneSequenceAcoustic().eval()
        # Simulate a learned change: the export must preserve it, not reload
        # parent weights merely because the runtime has the old dense class.
        with torch.no_grad():model.ctc.bias.add_(torch.arange(40)*.02)
        contract={'architecture':'mel_phone_frame_ce_sequence','parent_contract':{'architecture':'mel_phone_frame_ce','initialization':'scratch'}}
        output=dense_checkpoint({'model':model.state_dict(),'step':19,'contract':contract},'frozen')
        self.assertNotIn('sequence_blank.bias',output['model'])
        self.assertEqual(output['contract']['adaptation_contract'],contract)
        self.assertEqual(output['contract']['adaptation_checkpoint_sha256'],'frozen')
        self.assertEqual(output['step'],19)
        dense=PhoneAcoustic().eval();dense.load_state_dict(output['model'])
        pcm=torch.randn(1,5000)*.02
        with torch.inference_mode():
            a,av=model(pcm);b,bv=dense(pcm)
        torch.testing.assert_close(a,b,atol=0,rtol=0);torch.testing.assert_close(av,bv,atol=0,rtol=0)

    def test_export_does_not_mislabel_original_human_phone_sequences_as_canonical_words(self):
        model=PhoneSequenceAcoustic()
        labels='original human sung-phone intervals in source order; adjacent repeats retained'
        contract={'architecture':'mel_phone_frame_ce_sequence','sequence_labels':labels,
            'parent_contract':{'architecture':'mel_phone_frame_ce','initialization':'scratch'}}
        output=dense_checkpoint({'model':model.state_dict(),'step':300,'contract':contract},'source')
        self.assertEqual(output['contract']['sequence_supervision'],labels)
        self.assertNotIn('author-word',output['contract']['training_stage'])
        self.assertEqual(output['contract']['adaptation_contract'],contract)

    def test_empty_author_gap_ctc_uses_separate_blank_and_frame_normalization(self):
        pcm=np.random.default_rng(91).normal(0,.03,3280).astype(np.float32)
        class Corpus:
            def audio(self,identity):return pcm
            def example(self,record):
                return pcm,np.empty(0,dtype=np.int64),np.zeros(10,dtype=np.float32),np.ones(10,dtype=bool)
        model=PhoneSequenceAcoustic().eval();record={'id':'gap','left':0,'right':3280,'targets':[]}
        value,detail=mixture_loss(model,Corpus(),record,'cpu')
        _,sequence,voice,_=model.forward_sequence_chunk(torch.from_numpy(pcm)[None])
        expected=-sequence.log_softmax(-1)[0,:,0].mean()+.1*torch.nn.functional.binary_cross_entropy_with_logits(voice,torch.zeros_like(voice))
        torch.testing.assert_close(value,expected)
        self.assertEqual(detail['phones'],0);self.assertEqual(detail['weak_negative_frames'],10)
        value.backward();self.assertGreater(float(model.sequence_blank.bias.grad.abs().sum()),0)

    def test_short_vocalization_sequence_has_same_per_frame_loss_scale_as_gap(self):
        pcm=np.random.default_rng(92).normal(0,.03,3280).astype(np.float32)
        class Corpus:
            def audio(self,identity):return pcm
            def example(self,record):return pcm,np.array([3,3]),np.zeros(10,dtype=np.float32),np.zeros(10,dtype=bool)
        model=PhoneSequenceAcoustic().eval();record={'id':'vocalization','left':0,'right':3280,'targets':[3,3]}
        value,detail=mixture_loss(model,Corpus(),record,'cpu')
        _,sequence,_,_=model.forward_sequence_chunk(torch.from_numpy(pcm)[None])
        expected=torch.nn.functional.ctc_loss(sequence.log_softmax(-1).transpose(0,1),torch.tensor([3,3]),[10],[2],reduction='sum')/10
        torch.testing.assert_close(value,expected);self.assertEqual(detail['phones'],2)

    def test_resume_canonicalization_preserves_strict_data_and_model_guards(self):
        import copy,json
        old={'sources':{'train_phone_sequence.py':'old','phone_model.py':'same'},'labels':('sil','AA'),'steps':3000,'rows':'fixed'}
        serialized=json.loads(json.dumps(old))
        self.assertEqual(canonical_contract(old),serialized)
        new=copy.deepcopy(serialized);new['sources']['train_phone_sequence.py']='repaired'
        validate_repair_fork(old,new,'old')
        for field,value in (('steps',1000),('rows','changed')):
            invalid=copy.deepcopy(new);invalid[field]=value
            with self.assertRaisesRegex(ValueError,'more than'):validate_repair_fork(old,invalid,'old')
        invalid=copy.deepcopy(new);invalid['sources']['phone_model.py']='changed'
        with self.assertRaisesRegex(ValueError,'more than'):validate_repair_fork(old,invalid,'old')
        with self.assertRaisesRegex(ValueError,'snapshot'):validate_repair_fork(old,new,'unknown')


if __name__=='__main__':unittest.main()
