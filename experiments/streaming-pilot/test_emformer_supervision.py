"""Independent frame-center arithmetic and real-right-context requirements."""
import unittest
import numpy as np
from emformer_supervision import training_window


class SupervisionContracts(unittest.TestCase):
    def test_source_crop_selects_exact_global_centers_and_bounded_real_context(self):
        for left,right in ((0,5.123),(.02,3.0),(9.06,15.19),(100.32,109.999)):
            record={'left':round(left*16000),'right':round(right*16000),'targets':[2,3,4]}
            window=training_window(record,120*16000)
            self.assertEqual(window['start']%2560,0)
            self.assertGreaterEqual(window['priming_seconds'],0);self.assertLessEqual(window['priming_seconds'],8)
            centers=window['start']+240+np.arange(window['main_feature_frames']//4)*640
            selected=np.flatnonzero((centers>=record['left'])&(centers<record['right']))
            np.testing.assert_array_equal(selected,np.arange(window['first'],window['last']))
            # Last required spectral center has its full real400sample window.
            self.assertEqual(window['end']-window['start'],(window['main_feature_frames']+3)*160+200)
            self.assertGreater(window['end'],record['right']);self.assertLessEqual(window['end']-record['right'],.2125*16000)

    def test_repeated_targets_and_missing_context_are_not_silently_zeroed(self):
        repeated={'left':0,'right':16000,'targets':[2]*20}
        with self.assertRaisesRegex(ValueError,'insufficient40msCTCframes'):training_window(repeated,20000)
        gap={'left':0,'right':16000,'targets':[]}
        with self.assertRaisesRegex(ValueError,'insufficient_real_right_context'):training_window(gap,16000)
        window=training_window(gap,20000)
        self.assertEqual(window['last']-window['first'],25)


if __name__=='__main__':unittest.main()
