import unittest
import numpy as np
from nus48e import parse_annotations,label_centers
from nus_phone_onsets import onset_targets


class OriginalPhoneOnsetTargets(unittest.TestCase):
    def source(self,text,duration=.4):
        rows=parse_annotations(text,duration)
        centers=np.arange(.0125,duration-.005,.02);dense,_=label_centers(rows,centers)
        return rows,centers,dense

    def test_adjacent_identical_phones_have_distinct_source_onsets(self):
        rows,centers,dense=self.source('0 .08 AA\n.08 .16 AA\n.16 .4 sil')
        events,known,detail=onset_targets(rows,centers,dense)
        self.assertEqual(np.flatnonzero(events).tolist(),[0,4]);self.assertTrue(known.all())
        self.assertEqual([row['source_interval_index'] for row in detail['accepted']],[0,1])
        self.assertTrue(all(0<=row['delay_seconds']<.02 for row in detail['accepted']))
        # A crop inside an ongoing phone does not invent an onset at its edge.
        self.assertEqual(float(events[1:4].sum()),0.)

    def test_short_unresolvable_phone_masks_event_targets_without_rewriting_dense_labels(self):
        rows,centers,dense=self.source('0 .1 AA\n.1 .11 T\n.11 .4 IY')
        original=dense.copy();events,known,detail=onset_targets(rows,centers,dense)
        np.testing.assert_array_equal(original,dense)
        self.assertFalse(known[4]);self.assertFalse(known[5])
        self.assertEqual(np.flatnonzero(events).tolist(),[0])
        self.assertEqual(detail['excluded'][0]['reason'],'no_frame_center_inside_original_phone')

    def test_original_zero_phone_unknown_overlap_and_source_change_remain_guarded(self):
        rows,centers,dense=self.source('0 .2 AA\n.1 .1 T\n.19 .4 IY')
        events,known,detail=onset_targets(rows,centers,dense)
        self.assertTrue(detail['excluded']);self.assertFalse(known[np.argmin(abs(centers-.1))])
        changed=dense.copy();changed[0]=0
        with self.assertRaisesRegex(ValueError,'source changed'):onset_targets(rows,centers,changed)


if __name__=='__main__':unittest.main()
