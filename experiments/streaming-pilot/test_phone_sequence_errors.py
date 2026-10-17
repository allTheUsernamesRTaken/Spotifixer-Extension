import unittest
from diagnose_human_phone_ctc import edit_breakdown


class SequenceErrorCounts(unittest.TestCase):
    def test_empty_output_is_deletion_not_improved_per(self):
        result=edit_breakdown([1,1,2],[])
        self.assertEqual((result['errors'],result['deletions'],result['insertions'],result['substitutions']),(3,3,0,0))

    def test_distinct_edit_types_and_exact_sequences(self):
        for reference,hypothesis,key in (([1,2,3],[1,3],'deletions'),([1,2],[1,3],'substitutions'),([1,2],[1,2,3],'insertions')):
            result=edit_breakdown(reference,hypothesis);self.assertEqual(result['errors'],1);self.assertEqual(result[key],1)
        self.assertEqual(edit_breakdown([1,1,2],[1,1,2])['errors'],0)


if __name__=='__main__':unittest.main()
