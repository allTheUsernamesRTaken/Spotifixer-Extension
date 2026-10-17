import unittest
import numpy as np
from nus48e import parse_annotations,label_centers,CLASSES
from nus_phone_sequences import sequence_target


class HumanSequenceContracts(unittest.TestCase):
    def target(self,text,left=0.,right=.4,centers=None):
        rows=parse_annotations(text,1.)
        if centers is None:centers=np.arange(.0125,right-.005,.02)
        dense,_=label_centers(rows,centers)
        return sequence_target(rows,left,right,centers,dense)

    def test_adjacent_identical_human_intervals_are_distinct_without_invented_times(self):
        value,reason=self.target('0 .1 AA\n.1 .2 AA\n.2 .3 sil\n.3 .4 T\n')
        self.assertIsNone(reason);self.assertEqual(value['tokens'],[CLASSES.index('AA')]*2+[CLASSES.index('T')])
        self.assertEqual(value['source_interval_indices'],[0,1,3]);self.assertEqual(value['minimum_ctc_frames'],4)

    def test_word_markers_silence_and_short_fully_contained_phones(self):
        value,reason=self.target('0 .1 AA\n.1 .1 sp\n.1 .11 T\n.11 .4 sil\n')
        self.assertIsNone(reason);self.assertEqual(value['tokens'],[CLASSES.index('AA'),CLASSES.index('T')])
        value,reason=self.target('0 .4 sil\n.4 .5 AA\n')
        self.assertIsNone(reason);self.assertEqual(value['tokens'],[])

    def test_unknown_overlaps_zero_phones_and_even_subframe_gaps_are_not_omitted(self):
        for text in ('0 .2 AA\n.19 .4 T', '0 .2 AA\n.2 .2 T\n.2 .4 sil',
                     '0 .1 AA\n.1 .2 sp\n.2 .4 T', '0 .1 AA\n.101 .4 T'):
            target,reason=self.target(text);self.assertIsNone(target);self.assertIsNotNone(reason)

    def test_partial_edge_phone_and_changed_dense_source_rejected(self):
        target,reason=self.target('0 .395 AA\n.395 .5 T');self.assertIsNone(target)
        self.assertEqual(reason,'tiny_partial_edge_phone')
        rows=parse_annotations('0 .4 AA');centers=np.array([.02,.04])
        with self.assertRaisesRegex(ValueError,'source changed'):sequence_target(rows,0,.4,centers,np.zeros(2,dtype=int))


if __name__=='__main__':unittest.main()
