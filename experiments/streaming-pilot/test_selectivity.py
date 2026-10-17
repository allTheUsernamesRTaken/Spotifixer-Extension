import copy
import unittest
from evaluate_selectivity import filter_events


class SelectivityContracts(unittest.TestCase):
    def test_only_removes_display_and_preserves_received_clocks_and_original(self):
        events=[{'line_index':2,'conditional_line_mass':.98,'available_at':4.7,'prefix_end':4.2,
                 'boundary':3.5,'revisions':[{'start':3.6}]},
                {'line_index':None,'conditional_line_mass':1.,'available_at':4.9,'prefix_end':4.4}]
        saved=copy.deepcopy(events);filtered=filter_events(events,'conditional_line_mass',.99)
        self.assertEqual(events,saved);self.assertIsNone(filtered[0]['line_index']);self.assertIsNone(filtered[0]['boundary'])
        self.assertEqual(filtered[0]['revisions'],[]);self.assertIsNone(filtered[1]['line_index'])
        self.assertEqual([e['available_at'] for e in filtered],[e['available_at'] for e in events])
        self.assertEqual([e['prefix_end'] for e in filtered],[e['prefix_end'] for e in events])
        self.assertEqual(filter_events(events,'conditional_line_mass',0.),events)

    def test_missing_nonfinite_or_nonprobability_confidence_rejected(self):
        for value in (None,float('nan'),float('inf'),-.1,1.1):
            with self.assertRaises(ValueError):filter_events([{'line_index':0,'line_mass':value}],'line_mass',.95)


if __name__=='__main__':unittest.main()
