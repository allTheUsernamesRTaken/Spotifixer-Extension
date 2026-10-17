import unittest
import numpy as np
from diagnose_onset_matching import position_scores


class OracleDiagnosisSanity(unittest.TestCase):
    def test_oracle_recovers_separate_repeated_phone_occurrences_and_gap(self):
        labels=np.array([0,1,1,1,1,0,2,2,0]);reference=np.array([-1,0,0,1,1,-1,2,2,-1])
        onset=np.array([0,1,0,1,0,0,1,0,0]);voice=(labels>0).astype(float)
        probability=np.full((len(labels),40),1e-4/39);probability[np.arange(len(labels)),labels]=1-1e-4
        score=position_scores([1,1,2],np.log(probability),np.clip(onset,1e-4,1-1e-4),np.clip(voice,1e-4,1-1e-4),reference)
        self.assertEqual(score['correct_occurrence_frames'],score['sung_frames'])
        self.assertEqual(score['gap_predicted_phone_frames'],0)


if __name__=='__main__':unittest.main()
