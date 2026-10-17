"""Schedule bounds and immutable own-scratch parent lineage, no GPU work."""
import copy
from pathlib import Path
import tempfile
import unittest
import torch
from continue_mel import rates,prepare_parent
from data import HERE,sha256


class ContinuationContracts(unittest.TestCase):
    def test_declared_rates_decay_monotonically_to_tenth(self):
        values=[rates(step,31,.0001,.0002) for step in range(31)]
        self.assertEqual(values[0],(.0001,.0002))
        self.assertAlmostEqual(values[-1][0],.00001);self.assertAlmostEqual(values[-1][1],.00002)
        self.assertTrue(all(a[0]>=b[0] and a[1]>=b[1] for a,b in zip(values,values[1:])))
        for step,total,first,second in ((-1,5,.0001,.0002),(5,5,.0001,.0002),(0,5,0,.0002),(0,5,.0001,.01)):
            with self.assertRaises(ValueError):rates(step,total,first,second)

    def test_parent_snapshot_preserves_lineage_and_rejects_changed_sources_or_pretraining(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);source=root/'input.pt';output=root/'continuation';output.mkdir()
            contract={'architecture':'mel','initialization':'scratch','source':'musdb',
                'voice_supervision':'original studio vocal stem RMS proxy',
                'sources':{name:sha256(HERE/name) for name in ('model.py','mel_model.py','incremental_model.py','musdb_corpus.py')}}
            checkpoint={'step':7180,'contract':contract,'optimizer':{'state':{'own_moments':[1,2,3]}},'rng':(1,2,3)}
            torch.save(checkpoint,source);expected=sha256(source)
            actual,digest=prepare_parent(source,output)
            self.assertEqual(digest,expected);self.assertEqual(actual,checkpoint)
            source.write_bytes(b'the original later changed')
            restored,digest=prepare_parent(source,output)
            self.assertEqual(restored,checkpoint);self.assertEqual(digest,expected)
            self.assertEqual(sha256(output/'parent.pt'),expected)
            for mutation in ({'initialization':'pretrained'},{'parent_checkpoint_sha256':'a'},
                             {'sources':{**contract['sources'],'mel_model.py':'changed'}}):
                invalid=root/('invalid-'+str(len(list(root.iterdir()))));invalid.mkdir()
                payload=copy.deepcopy(checkpoint);payload['contract'].update(mutation);torch.save(payload,invalid/'parent.pt')
                with self.assertRaises(ValueError):prepare_parent(source,invalid)


if __name__=='__main__':unittest.main()
