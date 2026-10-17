import json
from pathlib import Path
import tempfile
import unittest
from data import sha256
from replay_emformer_phone import materialize_checkpoint


class FrozenCheckpointMaterialization(unittest.TestCase):
    def test_copy_default_preserves_existing_behavior_without_export_receipt(self):
        with tempfile.TemporaryDirectory() as name:
            source=Path(name)/'weights.pt';source.write_bytes(b'fixture')
            target=Path(name)/'copy.pt';self.assertEqual(materialize_checkpoint(source,target),{'mode':'copy'})
            self.assertFalse(source.samefile(target));self.assertEqual(source.read_bytes(),target.read_bytes())

    def test_link_is_same_frozen_file_and_does_not_change_original_bytes(self):
        with tempfile.TemporaryDirectory() as name:
            source=Path(name)/'weights.pt';source.write_bytes(b'frozen inference fixture')
            receipt={'output_sha256':sha256(source),'output_bytes':source.stat().st_size,
                'operation':'inference-only export, unchanged model tensors and full training contract; source resumable state retained'}
            source.with_suffix('.json').write_text(json.dumps(receipt));target=Path(name)/'link.pt'
            result=materialize_checkpoint(source,target,'hardlink')
            self.assertTrue(source.samefile(target));self.assertEqual(result['frozen_export_sha256'],sha256(source))
            self.assertEqual(source.read_bytes(),b'frozen inference fixture')
            with self.assertRaises(FileExistsError):materialize_checkpoint(source,target,'hardlink')

    def test_missing_or_mismatched_receipt_is_rejected_before_link_creation(self):
        with tempfile.TemporaryDirectory() as name:
            source=Path(name)/'weights.pt';source.write_bytes(b'fixture');target=Path(name)/'link.pt'
            with self.assertRaisesRegex(ValueError,'receipt'):materialize_checkpoint(source,target,'hardlink')
            source.with_suffix('.json').write_text(json.dumps({'output_sha256':'wrong'}))
            with self.assertRaisesRegex(ValueError,'differs'):materialize_checkpoint(source,target,'hardlink')
            self.assertFalse(target.exists());self.assertEqual(source.read_bytes(),b'fixture')


if __name__=='__main__':unittest.main()
