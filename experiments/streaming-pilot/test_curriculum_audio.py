"""Training attenuation preserves exact recording clocks and mixture baseline."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import wave
import numpy as np
from curriculum_audio import StudioAudio,background_gain,interpolate
from data import sha256


class CurriculumContracts(unittest.TestCase):
    def test_gain_is_deterministic_bounded_and_becomes_full_mixture(self):
        self.assertEqual([background_gain(0,i) for i in range(4)],[0.,.25,.5,1.])
        for i in range(4):
            values=[background_gain(step,i) for step in (0,1,100,749,1500,3000)]
            self.assertTrue(all(0<=v<=1 for v in values));self.assertTrue(all(a<=b for a,b in zip(values,values[1:])))
            self.assertEqual(values[-1],1.)
        for args in ((-1,0),(0,4),(0,-1),(0,0,0)):
            with self.assertRaises(ValueError):background_gain(*args)

    def test_exact_endpoints_bounded_pcm_and_partition_invariance(self):
        rng=np.random.default_rng(8);mix=rng.uniform(-1,1,100).astype(np.float32);vocal=rng.uniform(-1,1,100).astype(np.float32)
        original=mix.copy();source=vocal.copy()
        np.testing.assert_array_equal(interpolate(mix,vocal,1),mix)
        np.testing.assert_array_equal(interpolate(mix,vocal,0),vocal)
        for gain in (.13,.5,.91):
            whole=interpolate(mix,vocal,gain)
            np.testing.assert_array_equal(whole,np.r_[interpolate(mix[:17],vocal[:17],gain),interpolate(mix[17:],vocal[17:],gain)])
            self.assertLessEqual(abs(whole).max(),1)
        np.testing.assert_array_equal(mix,original);np.testing.assert_array_equal(vocal,source)
        for value in (-.1,1.1,float('nan')):
            with self.assertRaises(ValueError):interpolate(mix,vocal,value)
        with self.assertRaises(ValueError):interpolate(mix,vocal[:-1],.5)

    def test_real_mixture_needs_no_vocal_read_and_studio_hash_clock_are_checked(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);mix=np.arange(100,dtype=np.float32)/100
            row={'hashes':{}};song={'audio':root/'audio.wav','row':row}
            corpus=SimpleNamespace(songs={'one':song},audio=lambda _:mix)
            audio=StudioAudio(corpus)
            np.testing.assert_array_equal(audio.interval('one',10,80,1),mix[10:80])
            with wave.open(str(root/'original-vocals.wav'),'wb') as handle:
                handle.setnchannels(1);handle.setsampwidth(2);handle.setframerate(16000);handle.writeframes(np.arange(100,dtype='<i2').tobytes())
            row['hashes']['original-vocals.wav']=sha256(root/'original-vocals.wav')
            prefix=audio.interval('one',10,35,.25);section=audio.interval('one',35,80,.25)
            np.testing.assert_array_equal(np.r_[prefix,section],audio.interval('one',10,80,.25))
            with self.assertRaises(ValueError):audio.interval('one',10,101,.25)
            audio.vocals.cache_clear();row['hashes']['original-vocals.wav']='wrong'
            with self.assertRaisesRegex(ValueError,'source changed'):audio.interval('one',10,80,.25)


if __name__=='__main__':unittest.main()
