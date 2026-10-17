import unittest
import numpy as np
import torch
from diagnose_onset_matching import position_scores,received_full_outputs
from phone_onset_model import PhoneOnsetEventAcoustic
from model import RECEPTIVE,STRIDE


class OracleDiagnosisSanity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_oracle_recovers_separate_repeated_phone_occurrences_and_gap(self):
        labels=np.array([0,1,1,1,1,0,2,2,0]);reference=np.array([-1,0,0,1,1,-1,2,2,-1])
        onset=np.array([0,1,0,1,0,0,1,0,0]);voice=(labels>0).astype(float)
        probability=np.full((len(labels),40),1e-4/39);probability[np.arange(len(labels)),labels]=1-1e-4
        score=position_scores([1,1,2],np.log(probability),np.clip(onset,1e-4,1-1e-4),np.clip(voice,1e-4,1-1e-4),reference)
        self.assertEqual(score['correct_occurrence_frames'],score['sung_frames'])
        self.assertEqual(score['gap_predicted_phone_frames'],0)

    def test_unknown_reference_frames_are_not_scored_as_instrumental_gaps(self):
        probability=np.full((3,40),1e-4/39);probability[:,1]=1-1e-4
        score=position_scores([1],np.log(probability),np.full(3,.9),np.full(3,.9),np.array([-100,0,0]))
        self.assertEqual(score['sung_frames'],2);self.assertEqual(score['gap_frames'],0)

    def test_full_received_mode_preserves_partial_packet_and_original_frame_clock(self):
        model=PhoneOnsetEventAcoustic([1.]*40,12.,seed=17).eval()
        pcm=np.random.default_rng(18).normal(0,.01,size=3840*4+173).astype(np.float32)
        raw,onset,voice=received_full_outputs(model,pcm)
        with torch.no_grad():dense,boundary,activity,_=model.forward_onset_chunk(torch.from_numpy(pcm)[None])
        self.assertEqual(len(raw),(len(pcm)-RECEPTIVE)//STRIDE+1)
        np.testing.assert_allclose(raw,dense[0].log_softmax(-1).numpy(),atol=2e-6)
        np.testing.assert_allclose(onset,(boundary[0]-np.log(12.)).sigmoid().numpy(),atol=2e-6)
        np.testing.assert_allclose(voice,activity[0].sigmoid().numpy(),atol=2e-6)


if __name__=='__main__':unittest.main()
