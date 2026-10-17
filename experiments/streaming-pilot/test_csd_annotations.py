import unittest
from audit_csd_sample import syllables,activity_triage
import numpy as np


class HumanSyllableSourceContracts(unittest.TestCase):
    def test_original_times_phone_sets_and_overlaps_are_preserved(self):
        rows=syllables('start,end,pitch,syllable\n0.1234,0.5,60,d_ou\n0.49,0.9,62,eo\n',1.)
        self.assertEqual(rows[0]['start'],.1234);self.assertEqual(rows[0]['syllable'],'d_ou')
        self.assertEqual(rows[1]['start'],.49);self.assertEqual(rows[1]['flags'],['overlapping_original_syllables'])

    def test_invalid_or_reordered_source_is_rejected_instead_of_fixed(self):
        for text in ('start,end,pitch,syllable\n0,1.1,60,d_ou\n',
            'start,end,pitch,syllable\n0,.2,60,d__ou\n',
            'start,end,pitch,syllable\n.5,.8,60,eo\n.1,.2,62,d_ou\n'):
            with self.assertRaises(ValueError):syllables(text,1.)

    def test_global_offset_probe_reports_late_audio_without_shifting_labels(self):
        rows=[{'start':1.,'end':2.},{'start':3.,'end':3.5}]
        pcm=np.zeros(7*16000,dtype=np.float32)
        for row in rows:pcm[round((row['start']+1)*16000):round((row['end']+1)*16000)]=.1
        observed,_,_=activity_triage(pcm,rows)
        # A25ms RMS window can cross the energy gate one20ms center early.
        self.assertLessEqual(abs(observed['best_global_lag_seconds']-1.),.020001)
        self.assertEqual(observed['decision'],'quarantine_large_global_offset_candidate')
        self.assertEqual(rows[0]['start'],1.)


if __name__=='__main__':unittest.main()
