import unittest
import numpy as np
from train_phone_ce import learning_rate,class_weights


class PhoneTrainingContracts(unittest.TestCase):
    def test_warmup_decay_and_train_prior_normalization(self):
        self.assertAlmostEqual(learning_rate(0,4000),.000003)
        self.assertAlmostEqual(learning_rate(99,4000),.0003)
        self.assertAlmostEqual(learning_rate(3999,4000),.00003)
        counts=np.arange(40,dtype=np.int64)**2;weights=class_weights(counts)
        self.assertTrue(np.isfinite(weights).all());self.assertTrue((weights>0).all())
        self.assertAlmostEqual(float(np.dot(weights,counts/counts.sum())),1.,places=6)
        self.assertGreater(weights[1],weights[-1])
        for values in (np.zeros(40),np.ones(39),-np.ones(40)):
            with self.assertRaises(ValueError):class_weights(values)


if __name__=='__main__':unittest.main()
