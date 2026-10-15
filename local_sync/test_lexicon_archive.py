import json
import math
import os
from pathlib import Path
import struct
import tempfile
import unittest
import zlib
from local_sync.lexicon_archive import ArchivedLexicon, ARC, ENTRY, digest
from local_sync.fst_index import IndexedLexicon, build_index
from local_sync.test_fst_index import fixture
from local_sync.pack_lexicon import prepare
import time


def archive_fixture(root):
    core = bytearray()
    for final, arcs in [(math.inf, [(0, 0, .5, 1), (1, 0, .5, 2)]),
                        (0., []), (math.inf, [(0, 0, 0., 1)])]:
        core += struct.pack('<fI', final, len(arcs))
        for arc in arcs:
            core += ARC.pack(*arc)
    (root / 'core.bin').write_bytes(core)
    index, blobs = bytearray(), bytearray()
    for word, phone, weight in [(11, 10, 0.), (22, 20, .25), (33, 30, .75)]:
        raw = struct.pack('<II', 1, 1) + ARC.pack(phone, word, weight, 0)
        raw += struct.pack('<fI', math.inf, 1) + ARC.pack(phone + 1, 0, 0., -2)
        compressed = zlib.compress(raw)
        index += ENTRY.pack(word, len(blobs), len(compressed), len(raw), zlib.crc32(raw))
        blobs += compressed
    (root / 'words.idx').write_bytes(index)
    (root / 'lexicon.bin').write_bytes(blobs)
    (root / 'archive.json').write_text(json.dumps({'schema': 1, 'words': 3, 'source_sha256': 'fixture',
        'files': {name: {'bytes': (root / name).stat().st_size, 'sha256': digest(root / name)}
                  for name in ['core.bin', 'words.idx', 'lexicon.bin']}}))


class Tests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('SPOTIFIXER_ARCHIVE_BUILDER'), 'Opt-in compiled WSL archive builder')
    def test_native_builder_roundtrip_and_shared_state_refusal(self):
        builder = Path(os.environ['SPOTIFIXER_ARCHIVE_BUILDER']).resolve()
        with tempfile.TemporaryDirectory(dir=Path('local_sync/.state').resolve()) as directory:
            root = Path(directory)
            source = root / 'L.fst'
            fixture(source)
            build_index(source, root / 'index')
            prepare(source, root / 'index', root / 'archive', time.time() + 30, builder)
            packed = ArchivedLexicon(root / 'archive')
            original = IndexedLexicon(source, root / 'index')
            try:
                for words in [[11], [11, 22, 33], [99]]:
                    a, b = root / ('a' + str(words) + '.fst'), root / ('b' + str(words) + '.fst')
                    original.extract(words, a)
                    packed.extract(words, b)
                    self.assertEqual(a.read_bytes(), b.read_bytes())
            finally:
                original.close()
                packed.close()
            # Two different words now share a private state. The format cannot
            # represent that graph losslessly, so the builder must refuse it.
            data = bytearray(source.read_bytes())
            from local_sync.fst_index import header
            with source.open('rb') as stream:
                start = header(stream)['header_bytes']
            # state0 has two arcs; state1's second root arc points at state3.
            second_root_target = start + 12 + 2 * 16 + 12 + 16 + 12
            struct.pack_into('<i', data, second_root_target, 3)
            source.write_bytes(data)
            build_index(source, root / 'shared-index')
            import subprocess
            with self.assertRaises(subprocess.CalledProcessError):
                prepare(source, root / 'shared-index', root / 'refused', time.time() + 30, builder)
            self.assertFalse((root / 'refused/archive.json').exists())

    def test_archived_subsets_are_byte_identical_to_source_extraction(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture(root / 'L.fst')
            build_index(root / 'L.fst', root / 'index')
            archive_fixture(root)
            original = IndexedLexicon(root / 'L.fst', root / 'index')
            packed = ArchivedLexicon(root)
            try:
                for words in [[11], [33, 11], [11, 22, 33], [99]]:
                    name = '-'.join(map(str, words))
                    a, b = root / (name + '-original.fst'), root / (name + '-packed.fst')
                    original.extract(words, a)
                    packed.extract(words, b)
                    self.assertEqual(a.read_bytes(), b.read_bytes())
            finally:
                original.close()
                packed.close()

    def test_corruption_and_limits_refuse_a_completed_subset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive_fixture(root)
            packed = ArchivedLexicon(root)
            try:
                with self.assertRaises(ValueError):
                    packed.extract([11], root / 'limited.fst', max_states=3)
                self.assertFalse((root / 'limited.fst').exists())
            finally:
                packed.close()
            path = root / 'lexicon.bin'
            data = bytearray(path.read_bytes())
            data[10] ^= 1
            path.write_bytes(data)
            packed = ArchivedLexicon(root)
            try:
                with self.assertRaises((ValueError, zlib.error)):
                    packed.extract([11], root / 'corrupt.fst')
                self.assertFalse((root / 'corrupt.fst').exists())
            finally:
                packed.close()

    def test_truncated_index_rejected_at_open(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive_fixture(root)
            path = root / 'words.idx'
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                ArchivedLexicon(root)

    def test_same_size_index_corruption_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive_fixture(root)
            path = root / 'words.idx'
            data = bytearray(path.read_bytes())
            data[0] ^= 1
            path.write_bytes(data)
            with self.assertRaisesRegex(ValueError, 'word index'):
                ArchivedLexicon(root)


if __name__ == '__main__':
    unittest.main()
