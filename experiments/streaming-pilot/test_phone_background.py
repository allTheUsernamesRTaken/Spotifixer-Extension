import random
from pathlib import Path
import tempfile
import unittest
import wave
import numpy as np
from phone_background import overlay,AugmentedCorpus,Backgrounds
from data import atomic_json,sha256


class PhoneBackgroundContracts(unittest.TestCase):
    def test_shared_gain_preserves_clock_targets_and_avoids_clipping(self):
        rng=np.random.default_rng(7);target=rng.uniform(-.5,.5,64080).astype(np.float32);prefix=rng.uniform(-.3,.3,128000).astype(np.float32)
        background=rng.uniform(-.2,.2,64000).astype(np.float32);originals=[v.copy() for v in (target,prefix,background)]
        mixed,context,receipt=overlay(target,prefix,background,1350,-5.)
        joined=np.r_[prefix,target];bed=background[(np.arange(len(joined))+1350)%len(background)]
        expected=(joined+bed*receipt['background_gain'])/receipt['shared_peak_normalizer']
        np.testing.assert_array_equal(np.r_[context,mixed],expected.astype(np.float32))
        self.assertEqual(len(mixed),len(target));self.assertEqual(len(context),len(prefix))
        self.assertLessEqual(abs(np.r_[context,mixed]).max(),1.)
        for before,after in zip(originals,(target,prefix,background)):np.testing.assert_array_equal(before,after)

    def test_negative_examples_receive_audible_music_and_invalid_phase_rejected(self):
        bed=np.sin(np.arange(64000)*.03).astype(np.float32)*.1
        target=np.zeros(64080,dtype=np.float32);prefix=np.zeros(3200,dtype=np.float32)
        mixed,context,receipt=overlay(target,prefix,bed,0,0.)
        self.assertAlmostEqual(float(np.sqrt(np.mean(mixed**2))),.015,places=5)
        self.assertEqual(receipt['clean_rms_reference'],.015)
        with self.assertRaises(ValueError):overlay(target,prefix,bed,-1,0.)

    def test_overlay_rng_never_changes_original_crop_choices_or_human_targets(self):
        class Corpus:
            def example(self,*args,**kwargs):
                return np.ones(100,dtype=np.float32)*.1,np.ones(50,dtype=np.float32)*.05,np.arange(4),{'original':True}
        class Music:
            def mix(self,pcm,prefix,rng,snr):
                if snr is None:return pcm.copy(),prefix.copy(),{}
                rng.random();return pcm*.5,prefix*.5,{}
        crop_rng=random.Random(0);control_rng=random.Random(0);noise_rng=random.Random(991)
        augmented=AugmentedCorpus(Corpus(),Music(),noise_rng)
        for snr in (None,5,0,-5)*4:
            self.assertEqual(crop_rng.randrange(1000),control_rng.randrange(1000))
            augmented.snr_db=snr;pcm,prefix,target,record=augmented.example('fixture',0,4)
            np.testing.assert_array_equal(target,np.arange(4));self.assertEqual(record,{'original':True})
            self.assertEqual(float(pcm[0]),float(np.float32(.1 if snr is None else .05)))

    def test_background_hash_split_and_no_singing_margin_guards(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);audio=root/'one.wav'
            values=(np.sin(np.arange(64000)*.08)*2000).astype('<i2')
            with wave.open(str(audio),'wb') as handle:
                handle.setnchannels(1);handle.setsampwidth(2);handle.setframerate(16000);handle.writeframes(values.tobytes())
            row={'id':'one.wav','left_sample':4800,'right_sample':68800,'source_section_start':0.,'source_section_end':6.,
                'max_original_vocal_frame_rms':.0001,'vocal_rejection_threshold':.0003,'mixture_rms':.04,'sha256':sha256(audio)}
            manifest={'status':'complete','split':'train','test_backgrounds':False,'clips':[row]}
            atomic_json(root/'manifest.json',manifest)
            library=Backgrounds(root);self.assertEqual(len(library.audio(0)),64000)
            target=np.ones(1000,dtype=np.float32)*.1;prefix=np.zeros(320,dtype=np.float32)
            clean,context,_=library.mix(target,prefix,random.Random(0),None)
            np.testing.assert_array_equal(clean,target);np.testing.assert_array_equal(context,prefix)
            with self.assertRaisesRegex(ValueError,'intended source split'):Backgrounds(root,'valid')
            row['max_original_vocal_frame_rms']=.001;atomic_json(root/'manifest.json',manifest)
            with self.assertRaisesRegex(ValueError,'guard differs'):Backgrounds(root)
            row['max_original_vocal_frame_rms']=.0001;row['left_sample']=0;row['right_sample']=64000
            atomic_json(root/'manifest.json',manifest)
            with self.assertRaisesRegex(ValueError,'guard differs'):Backgrounds(root)
            row['left_sample']=4800;row['right_sample']=68800;row['sha256']='changed'
            atomic_json(root/'manifest.json',manifest)
            with self.assertRaisesRegex(ValueError,'identity'):Backgrounds(root)
            row['sha256']=sha256(audio);row['mixture_rms']=.001
            atomic_json(root/'manifest.json',manifest)
            with self.assertRaisesRegex(ValueError,'sufficiently clean'):Backgrounds(root)


if __name__=='__main__':unittest.main()
