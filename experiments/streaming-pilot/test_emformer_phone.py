import random
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from data import HERE
from emformer_phone import EmformerPhoneAcoustic,EmformerPhoneStream
from emformer_phone_data import EmformerPhoneData,phone_forward
from nus48e import CLASSES


class NativePhoneDataContracts(unittest.TestCase):
    def test_native_centers_unknown_mask_and_received_context(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);wave_path=root/'audio.wav'
            wave_path.with_name('phones.txt').write_text('0 0.6 sil\n0.6 1.0 AA\n1.0 1.0 sp\n1.0 1.5 T\n1.5 1.5 AH\n1.5 2.0 sil\n2.0 3.0 IY\n3.0 4.0 sil\n')
            class Corpus:
                songs={'train':{'audio':wave_path,'row':{'duration_seconds':4.}}}
                def audio(self,identity):return np.ones(64000,dtype=np.float32)*.03
            data=EmformerPhoneData(Corpus());record={'id':'train','first':20,'frames':100}
            pcm,labels,known,meta=data.example(record)
            self.assertTrue(all(c>=.4 for c in meta['center_seconds']))
            self.assertLessEqual(meta['end'],64000);self.assertGreater(meta['post_section_audio_seconds'],0)
            self.assertTrue(any(not k for k in known))  # Zero-duration AH masks neighborhood.
            for center,label in zip(meta['center_seconds'],labels):
                if .6<=center<1.:self.assertEqual(label,CLASSES.index('AA'))
            self.assertEqual(len(pcm),meta['end']-meta['start'])
            with self.assertRaisesRegex(ValueError,'real_right_context'):data.example({'id':'train','first':150,'frames':49})


class EmformerPhoneModelContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_scratch_shapes_packet_boundaries_and_future_exclusion(self):
        if not (HERE/'.models/emformer-v1/receipt.json').exists():self.skipTest('Cached official assets absent')
        model=EmformerPhoneAcoustic(initialization='scratch').eval()
        rng=np.random.default_rng(17);pcm=rng.normal(0,.03,18013).astype(np.float32)
        def run(values,size):
            stream=EmformerPhoneStream(model);out=[];times=[]
            for first in range(0,len(values),size):
                p,v,t=stream.accept(values[first:first+size]);self.assertEqual(p.shape[1],40);out.append(p);times.append(t)
            return torch.cat(out),torch.cat(times)
        a,at=run(pcm,3840);b,bt=run(pcm,997)
        torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-5);torch.testing.assert_close(at,bt,atol=0,rtol=0)
        prefix,pt=run(pcm[:10000],997)
        torch.testing.assert_close(prefix,a[:len(prefix)],atol=2e-5,rtol=2e-5)
        self.assertTrue(bool((pt<=10000/16000).all()))
        stream=EmformerPhoneStream(model);stream.accept(pcm[:3840]);stream.accept(pcm[3840:7680]);stream.reset()
        reset,_,rt=stream.accept(pcm[:3840]);fresh,_,ft=EmformerPhoneStream(model).accept(pcm[:3840])
        torch.testing.assert_close(reset,fresh,atol=0,rtol=0);torch.testing.assert_close(rt,ft,atol=0,rtol=0)
        with torch.inference_mode():
            empty,_=model(torch.zeros(1,201));self.assertEqual(empty.shape,(1,0,40))
            full,_=model(torch.from_numpy(pcm)[None])
            torch.testing.assert_close(a,full[0].log_softmax(-1),atol=3e-5,rtol=3e-5)
            model.train();training,_=model(torch.from_numpy(pcm)[None]);model.eval()
            torch.testing.assert_close(training,full,atol=0,rtol=0)

    def test_full_pretraining_differs_but_heads_and_fixed_normalization_match(self):
        if not (HERE/'.models/emformer-v1/receipt.json').exists():self.skipTest('Cached official assets absent')
        scratch=EmformerPhoneAcoustic(initialization='scratch').eval()
        pretrained=EmformerPhoneAcoustic(initialization='pretrained').eval()
        for first,second in zip(scratch.ctc.parameters(),pretrained.ctc.parameters()):torch.testing.assert_close(first,second,atol=0,rtol=0)
        for first,second in zip(scratch.voice.parameters(),pretrained.voice.parameters()):torch.testing.assert_close(first,second,atol=0,rtol=0)
        for name,value in scratch.features.state_dict().items():torch.testing.assert_close(value,pretrained.features.state_dict()[name],atol=0,rtol=0)
        a=dict(scratch.encoder.named_parameters());b=dict(pretrained.encoder.named_parameters())
        self.assertEqual(a.keys(),b.keys())
        # Constants such as zero biases/one scales can agree; learned matrices
        # must differ. No claim that every constant is randomly drawn.
        matrices=[name for name,value in a.items() if value.ndim>=2]
        self.assertGreater(len(matrices),10)
        self.assertTrue(all(not torch.equal(a[name],b[name]) for name in matrices))


if __name__=='__main__':unittest.main()
