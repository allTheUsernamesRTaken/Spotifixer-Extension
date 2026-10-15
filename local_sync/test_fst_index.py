import math
from pathlib import Path
import struct
import tempfile
import unittest
from local_sync.fst_index import MAGIC,OLABEL_SORTED,IndexedLexicon,build_index,header


def fixture(path):
    states=[(math.inf,[(0,0,.5,1),(1,0,.5,2)]),
            (0.,[(10,11,0.,3),(20,22,.25,4),(30,33,.75,5)]),
            (math.inf,[(0,0,0.,1)]),(math.inf,[(11,0,0.,1)]),
            (math.inf,[(21,0,0.,1)]),(math.inf,[(31,0,0.,1)])]
    with path.open('wb') as f:
        f.write(struct.pack('<i',MAGIC))
        for label in [b'vector',b'standard']:f.write(struct.pack('<i',len(label))+label)
        f.write(struct.pack('<iiQqqq',2,0,0,0,len(states),sum(len(a) for _,a in states)))
        for final,arcs in states:
            f.write(struct.pack('<fq',final,len(arcs)))
            for arc in arcs:f.write(struct.pack('<iifi',*arc))
    return states


def read_all(path):
    result=[]
    with path.open('rb') as f:
        info=header(f)
        for _ in range(info['states']):
            final,n=struct.unpack('<fq',f.read(12))
            result.append((final,[struct.unpack('<iifi',f.read(16)) for _ in range(n)]))
        assert not f.read()
    return result


class TestIndexedLexicon(unittest.TestCase):
    def test_large_sorted_state_keeps_every_requested_pronunciation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/'L.fst'
            arcs=[(word,word,.25,1) for word in range(1,1501)]+[(1501,10,.5,1)]
            arcs.sort(key=lambda a:a[1])
            with source.open('wb') as f:
                f.write(struct.pack('<i',MAGIC))
                for label in [b'vector',b'standard']:f.write(struct.pack('<i',len(label))+label)
                f.write(struct.pack('<iiQqqq',2,0,OLABEL_SORTED,0,2,len(arcs)+1))
                f.write(struct.pack('<fq',0.,len(arcs)))
                for arc in arcs:f.write(struct.pack('<iifi',*arc))
                f.write(struct.pack('<fq',math.inf,1));f.write(struct.pack('<iifi',2,0,0.,0))
            build_index(source,root/'index');reader=IndexedLexicon(source,root/'index')
            reader.extract([10,1000,1500],root/'subset.fst');reader.close()
            selected=read_all(root/'subset.fst')
            self.assertEqual(selected[0][1],[a for a in arcs if a[1] in [10,1000,1500]])
            self.assertEqual(selected[1][1],[(2,0,0.,0)])

    def test_exact_arcs_weights_and_epsilon_cycles_are_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/'L.fst';old=fixture(source)
            build_index(source,root/'index')
            reader=IndexedLexicon(source,root/'index')
            result=reader.extract([11,33],root/'subset.fst')
            reader.close()
            selected=read_all(root/'subset.fst');original_states=[0,1,2,3,5]
            mapping={state:i for i,state in enumerate(original_states)}
            expected=[(old[s][0],[(i,o,w,mapping[n]) for i,o,w,n in old[s][1] if o in [0,11,33]]) for s in original_states]
            self.assertEqual(selected,expected)
            self.assertEqual(result['states'],5)
            self.assertEqual(result['word_ids'],[11,33])

    def test_changed_source_rejects_stale_index(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/'L.fst';fixture(source);build_index(source,root/'index')
            source.write_bytes(source.read_bytes()+b'xxxx')
            with self.assertRaises(ValueError):IndexedLexicon(source,root/'index')

    def test_truncation_and_state_limits_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/'L.fst';fixture(source);build_index(source,root/'index')
            reader=IndexedLexicon(source,root/'index')
            with self.assertRaises(ValueError):reader.extract([11],root/'limited.fst',max_states=2)
            reader.close()
            self.assertFalse((root/'limited.fst').exists())
            truncated=root/'truncated.fst';truncated.write_bytes(source.read_bytes()[:-4])
            with self.assertRaises(ValueError):build_index(truncated,root/'bad-index')


if __name__=='__main__':unittest.main()
