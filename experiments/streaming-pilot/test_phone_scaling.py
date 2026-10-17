import unittest
from prepare_phone_scaling import pools


class ScalingPoolContracts(unittest.TestCase):
    def fixture(self):
        songs=[{'id':str(i),'artist_key':str(i//2),'title':'song'+str(i),'split':'train'} for i in range(8)]
        rows=[{'id':str(i),'text':'word','left':0,'right':16000,'targets':[1,2]} for i in range(8)]
        return {'songs':songs},rows

    def test_nested_artist_spread_is_order_independent_and_never_reads_dev(self):
        manifest,rows=self.fixture();a=pools(manifest,rows,(2,4))
        manifest['songs'].append({'id':'held','artist_key':'held','title':'never used','split':'valid'})
        manifest['songs'].reverse();b=pools(manifest,list(reversed(rows)),(2,4))
        self.assertEqual(a,b);self.assertEqual([r['artists'] for r in a],[2,4,4])
        self.assertTrue(set(a[0]['song_ids'])<set(a[1]['song_ids'])<set(a[2]['song_ids']))
        self.assertEqual(a[-1]['text_section_seconds'],8);self.assertEqual(a[-1]['canonical_phones'],16)

    def test_crossed_or_missing_songs_and_invalid_sizes_rejected(self):
        manifest,rows=self.fixture();manifest['songs'][0]['split']='valid'
        with self.assertRaisesRegex(ValueError,'training'):pools(manifest,rows,(2,4))
        manifest,rows=self.fixture()
        with self.assertRaisesRegex(ValueError,'size'):pools(manifest,rows,(9,))
        with self.assertRaisesRegex(ValueError,'training'):pools(manifest,rows+[dict(rows[0],id='missing')],(2,))


if __name__=='__main__':unittest.main()
