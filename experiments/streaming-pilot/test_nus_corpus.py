"""Source scope/identity, unknown-frame retention and exact crop-clock alignment."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
import wave
import numpy as np
import torch
from data import HERE,atomic_json,sha256
from incremental_model import supervised_chunk
from nus48e import CLASSES
from nus48e_corpus import NusCorpus
from phone_model import PhoneAcoustic


class NusCorpusContracts(unittest.TestCase):
    def fixture(self,root):
        rows=[];audio=(np.sin(np.arange(32000)*.08)*2000).astype('<i2')
        for split,singer in (('train','AAAA'),('valid','BBBB')):
            for index in (1,2):
                identity=f'{singer}-{index:02}';directory=root/identity;directory.mkdir()
                with wave.open(str(directory/'audio.wav'),'wb') as handle:
                    handle.setnchannels(1);handle.setsampwidth(2);handle.setframerate(16000);handle.writeframes(audio.tobytes())
                shutil.copyfile(directory/'audio.wav',directory/'source.wav');(directory/'phones.txt').write_text('synthetic unit fixture, not human quality evidence')
                labels=np.zeros(99,dtype=np.int64);labels[30:60]=1;labels[40]=-100
                np.savez_compressed(directory/'targets.npz',labels=labels,known=labels>=0)
                rows.append({'id':identity,'singer':singer,'split':split,'directory':identity,'prepared_samples':32000,
                    'hashes':{p.name:sha256(p) for p in directory.iterdir()}})
        manifest={'status':'complete','scope':'four-recording engineering pilot','classes':CLASSES,
            'source_sha256':{'nus48e.py':sha256(HERE/'nus48e.py')},'songs':rows}
        atomic_json(root/'manifest.json',manifest)
        review={'status':'complete','corpus_manifest_sha256':sha256(root/'manifest.json'),
                'recordings':[{'id':r['id'],'decision':'pass_activity_timing_triage'} for r in rows]}
        atomic_json(root/'audit.json',review)
        return manifest,review

    def test_exact_target_clock_unknown_labels_and_full_prefix_forward(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);self.fixture(root)
            with self.assertRaisesRegex(ValueError,'not the full'):NusCorpus(root,root/'audit.json')
            corpus=NusCorpus(root,root/'audit.json',allow_pilot=True)
            pcm,prefix,target,record=corpus.example('AAAA-01',30,20)
            self.assertEqual(record['left'],9600);self.assertEqual(len(prefix),9600)
            self.assertEqual(target[10],-100);self.assertEqual(len(target),20)
            torch.set_num_threads(4);model=PhoneAcoustic(seed=9).eval()
            with torch.inference_mode():
                full,_=model(torch.from_numpy(corpus.audio('AAAA-01'))[None])
                actual,_=supervised_chunk(model,torch.from_numpy(pcm)[None],torch.from_numpy(prefix)[None])
            torch.testing.assert_close(actual,full[:,30:50],atol=2e-5,rtol=2e-5)
            pcm[:]=0;self.assertGreater(float(abs(corpus.audio('AAAA-01')).sum()),0)

    def test_quarantine_hashes_and_real_scope_are_enforced(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);manifest,review=self.fixture(root)
            review['recordings'][-1]['decision']='quarantine_offset_or_drift_candidate';atomic_json(root/'audit.json',review)
            corpus=NusCorpus(root,root/'audit.json',allow_pilot=True);self.assertEqual(corpus.excluded,['BBBB-02'])
            manifest['scope']='full36train12dev supplementary sung-phone corpus';atomic_json(root/'manifest.json',manifest)
            review['corpus_manifest_sha256']=sha256(root/'manifest.json');atomic_json(root/'audit.json',review)
            with self.assertRaisesRegex(ValueError,'Incomplete prepared scope'):NusCorpus(root,root/'audit.json')
            manifest['scope']='four-recording engineering pilot';atomic_json(root/'manifest.json',manifest)
            review['corpus_manifest_sha256']=sha256(root/'manifest.json');atomic_json(root/'audit.json',review)
            with (root/'AAAA-01/targets.npz').open('ab') as handle:handle.write(b'changed')
            with self.assertRaisesRegex(ValueError,'labels changed'):NusCorpus(root,root/'audit.json',allow_pilot=True)


if __name__=='__main__':unittest.main()
