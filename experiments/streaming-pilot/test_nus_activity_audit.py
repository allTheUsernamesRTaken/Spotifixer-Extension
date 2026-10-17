import unittest
import numpy as np
from audit_nus48e import activity_curve


class ActivityTimingContracts(unittest.TestCase):
    def test_sign_and_offset_detected_without_altering_any_source_labels(self):
        rng=np.random.default_rng(7);labels=np.repeat(rng.integers(0,2,100),40);known=np.ones(len(labels),dtype=bool)
        original=labels.copy();energy=np.where(labels,.05,.0001)
        aligned=activity_curve(energy,labels,known)
        self.assertEqual(aligned['best_offset_seconds'],0.)
        shifted=activity_curve(np.r_[np.full(60,.0001),energy[:-60]],labels,known)
        self.assertAlmostEqual(shifted['best_offset_seconds'],1.2)
        self.assertGreater(shifted['correlation_gain'],.1)
        np.testing.assert_array_equal(original,labels)


if __name__=='__main__':unittest.main()
