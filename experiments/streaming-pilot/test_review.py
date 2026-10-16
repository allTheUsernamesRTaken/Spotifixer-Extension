"""Review checks must not upgrade coarse judgments into full human references."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from corpus import validate_review
from data import sha256


class ReviewContracts(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        (self.root/'mirror').mkdir()
        songs=[{'id':f'song{i}','split':'train' if i<2 else 'valid','lyrics_sha256':f'text{i}',
                'weak_lines':[{'text':'a sample line','start':1.,'end':2.}]} for i in range(3)]
        (self.root/'selection.json').write_text(json.dumps({'songs':songs}),encoding='utf-8')
        (self.root/'mirror/audio-receipts.json').write_text(json.dumps({'songs':{
            row['id']:{'wav_sha256':f'audio{i}','decoded_duration':10.} for i,row in enumerate(songs)}}),encoding='utf-8')
        self.review={'method':'human_listening_spotcheck','reviewer':'synthetic test fixture',
            'selection_sha256':sha256(self.root/'selection.json'),'clips':[
                {'id':f'song{i}','line':0,'wav_sha256':f'audio{i}','lyrics_sha256':f'text{i}',
                 'proposed_start':1.,'proposed_end':2.,'words':'yes','start':'right','end':'right'} for i in range(3)]}

    def tearDown(self): self.temp.cleanup()

    def validate(self,review):
        path=self.root/'review.json';path.write_text(json.dumps(review),encoding='utf-8')
        return validate_review(path,self.root)

    def test_positive_spotcheck_does_not_create_exact_annotations(self):
        self.assertEqual(self.validate(self.review),{})

    def test_wrong_or_uncertain_labels_reject_fit(self):
        for field,value in [('words','no'),('words','unsure'),('start','early'),('end','late'),('end','unreviewed')]:
            review=copy.deepcopy(self.review);review['clips'][0][field]=value
            with self.assertRaises(ValueError): self.validate(review)

    def test_identity_and_timing_changes_rejected(self):
        for field,value in [('id','unseen_test_song'),('line',3),('wav_sha256','stale'),('proposed_start',2.)]:
            review=copy.deepcopy(self.review);review['clips'][0][field]=value
            with self.assertRaises(ValueError): self.validate(review)

    def test_duplicates_and_missing_reviews_rejected(self):
        review=copy.deepcopy(self.review);review['clips'][1]=review['clips'][0]
        with self.assertRaises(ValueError): self.validate(review)
        review=copy.deepcopy(self.review);review['clips']=review['clips'][:2]
        with self.assertRaises(ValueError): self.validate(review)


if __name__=='__main__': unittest.main()
