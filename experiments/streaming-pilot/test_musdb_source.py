"""Source timing/ambiguity and exact public byte-range contracts, synthetic data."""
import io
import hashlib
import json
from pathlib import Path
import re
import tempfile
import time
import unittest
import wave
from unittest.mock import patch
import prepare_musdb as source
from musdb_corpus import MusdbCorpus,section_crops
from data import atomic_json,sha256
import numpy as np


class SourceContracts(unittest.TestCase):
    def test_coarse_sections_preserve_gaps_overlap_and_ambiguity(self):
        rows=source.sections(b'00:01 00:05 a sing a line\n00:04 00:09 b two voices\n00:11 00:14 c competing * words\n00:14 00:19 d\n')
        self.assertEqual([(r['start'],r['end']) for r in rows],[(1,5),(4,9),(11,14),(14,19)])
        self.assertEqual([r['clean_ctc_candidate'] for r in rows],[True,True,False,False])
        self.assertTrue(all(r['label_status']=='author_transcribed_section_not_exact_sung_boundaries' for r in rows))
        # Do not invent word boundaries or convert a section's entire interior
        # into certified singing activity.
        self.assertTrue(all('words' not in r and 'voice_mask' not in r for r in rows))
        ambiguous=source.sections(b'* 00:01 00:05 a unclear words')[0]
        self.assertTrue(ambiguous['ambiguity_flag']);self.assertFalse(ambiguous['clean_ctc_candidate'])
        for raw in (b'00:61 01:10 a bad seconds',b'00:04 00:04 a zero',
                    b'00:05 00:09 a first\n00:04 00:07 a reversed',b'not an annotation'):
            with self.assertRaises(ValueError):source.sections(raw)

    def test_artist_grouping_handles_known_alias_forms(self):
        self.assertEqual(source.artist_key('Triviul - One'),source.artist_key('Triviul feat. The Fiend - Two'))
        self.assertEqual(source.artist_key('The Easton Ellises (Baumi) - One'),source.artist_key('The Easton Ellises - Two'))
        self.assertNotEqual(source.artist_key('Another Artist - One'),source.artist_key('Triviul - One'))

    def test_range_seek_exact_and_reject_whole_file_fallback(self):
        payload=bytes(range(256))*500
        calls=[]
        class Response(io.BytesIO):
            status=206
            def __init__(self,left,right):
                super().__init__(payload[left:right+1])
                self.headers={'Content-Range':f'bytes {left}-{right}/{len(payload)}','ETag':'fixed-v1'}
        def open_range(request,timeout):
            match=re.fullmatch(r'bytes=(\d+)-(\d+)',request.get_header('Range'))
            self.assertIsNotNone(match);left,right=map(int,match.groups());calls.append((left,right))
            return Response(left,right)
        with patch.object(source,'SIZE',len(payload)),patch.object(source,'urlopen',side_effect=open_range):
            handle=source.RangeFile(time.time()+30)
            handle.seek(700);self.assertEqual(handle.read(321),payload[700:1021])
            self.assertEqual(handle.tell(),1021)
            handle.seek(-17,2);self.assertEqual(handle.read(),payload[-17:])
            self.assertEqual(handle.read(0),b'');self.assertEqual(len(calls),2)
            with self.assertRaises(ValueError):handle.seek(-1)
            def wrong_response(request,timeout):
                response=Response(0,9);response.status=200;return response
            with patch.object(source,'urlopen',side_effect=wrong_response):
                with self.assertRaises(ValueError):handle.fetch(0,10)
            def changed_response(request,timeout):
                response=Response(0,9);response.headers['ETag']='changed';return response
            with patch.object(source,'urlopen',side_effect=changed_response):
                with self.assertRaises(ValueError):handle.fetch(0,10)

    def test_section_crops_reject_ambiguous_and_overlapping_gap(self):
        labels=source.sections(b'00:00 00:03 a complete words\n00:02 00:04 d\n* 00:04 00:06 a unsure\n00:07 00:10 d\n')
        rows,rejects=section_crops('fixture',labels,10)
        self.assertEqual([(r['line'],r['left'],r['right']) for r in rows],[(0,0,48000),(3,112000,160000)])
        self.assertEqual(rejects,{'overlapping_gap':1,'ambiguous_polyphonic_or_empty':1})
        self.assertEqual(rows[1]['targets'],[])

    def test_corpus_stem_targets_ablation_and_hash_guards(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);songs=[]
            for identity,split in [('one','train'),('two','valid'),('three','train'),('four','train'),('five','train'),('six','valid')]:
                directory=root/identity;directory.mkdir()
                labels=source.sections(b'00:00 00:03 a complete words\n00:04 00:07 d\n')
                atomic_json(directory/'sections.json',labels)
                original=np.zeros(8*16000,dtype='<i2');original[16000:32000]=3000
                for filename,values in [('original-vocals.wav',original),('audio.wav',np.ones(8*16000,dtype='<i2')*100)]:
                    with wave.open(str(directory/filename),'wb') as handle:
                        handle.setnchannels(1);handle.setsampwidth(2);handle.setframerate(16000);handle.writeframes(values.tobytes())
                songs.append({'id':identity,'directory':identity,'split':split,'artist_key':identity,
                              'member':'train/'+identity+'.stem.mp4',
                              'duration_seconds':8,'hashes':{p.name:sha256(p) for p in directory.iterdir()}})
            manifest={'status':'complete','test_policy':'Directory metadata only; sealed',
                      'test_identities':['test/held - song.stem.mp4'],'songs':songs}
            atomic_json(root/'manifest.json',manifest)
            corpus=MusdbCorpus(root);text,gap=corpus.records['train'][:2]
            pcm,_,positive,known=corpus.example(text)
            self.assertTrue(np.all(pcm==np.float32(100/32768)))  # Acoustic input is mix, never stem.
            self.assertGreater(known.sum(),40);self.assertTrue(np.all(positive[known]==1))
            # Silent subparts inside a vocal section are unknown, not invented positives.
            self.assertFalse(known[0]);self.assertFalse(known[-1])
            _,_,negative,known=corpus.example(gap);self.assertTrue(known.any());self.assertFalse(negative.any())
            control=MusdbCorpus(root,voice_proxy=False)
            self.assertFalse(control.example(control.records['train'][0])[3].any())
            bad={'method':'human_musdb_section_spotcheck','manifest_sha256':sha256(root/'manifest.json'),
                 'reviewer':'fixture','songs':[]};atomic_json(root/'review.json',bad)
            with self.assertRaises(ValueError):MusdbCorpus(root,root/'review.json')
            # Synthetic review validates binding mechanics only, never a saved
            # real listening receipt. Expansion must preserve reviewed sources.
            report={'method':'human_musdb_section_spotcheck','manifest_sha256':sha256(root/'manifest.json'),
                    'reviewer':'synthetic unit fixture','songs':[]}
            for row in songs:
                labels=json.loads((root/row['directory']/'sections.json').read_text())
                report['songs'].append({'id':row['id'],'wav_sha256':row['hashes']['audio.wav'],
                    'sections_sha256':row['hashes']['sections.json'],'checks':[{'section_index':r['index'],
                    'start':r['start'],'end':r['end'],'text_sha256':hashlib.sha256(r['text'].encode()).hexdigest(),
                    'words':'right','recording':'right','truncation':'clear'} for r in labels]})
            atomic_json(root/'review.json',report);MusdbCorpus(root,root/'review.json')
            manifest['listening_audit_binding']={'manifest_sha256':report['manifest_sha256'],
                'songs':{r['id']:{k:r[k] for k in ('member','split','hashes')} for r in songs}}
            atomic_json(root/'manifest.json',manifest);MusdbCorpus(root,root/'review.json')
            owner={**report,'method':'owner_chat_report_after_listening','scope':'all_12_prepared_checks',
                   'checks_reviewed':12,'no_issues_reported':True,'owner_statement':'Synthetic unit fixture only',
                   'whole_song_accuracy_certified':False,'exact_sung_boundaries_certified':False}
            atomic_json(root/'owner.json',owner);MusdbCorpus(root,root/'owner.json')
            owner['exact_sung_boundaries_certified']=True;atomic_json(root/'owner.json',owner)
            with self.assertRaises(ValueError):MusdbCorpus(root,root/'owner.json')
            report['songs'][0]['checks'][0]['end']+=1;atomic_json(root/'review.json',report)
            with self.assertRaises(ValueError):MusdbCorpus(root,root/'review.json')
            path=root/'one/sections.json';path.write_text('[]')
            with self.assertRaises(ValueError):MusdbCorpus(root)


if __name__=='__main__':unittest.main()
