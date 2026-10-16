import unittest
from human_corpus import chart_crops,check_owner_report
from ultrastar import parse


class HumanSourceContracts(unittest.TestCase):
    def test_crop_does_not_include_neighbor_words_or_fill_gap(self):
        chart=parse('#TITLE:T\n#ARTIST:A\n#BPM:120\n#GAP:2000\n: 0 4 0 first\n- 5\n: 4 4 0 second\n- 9\n: 100 4 0 last\nE')
        rows=chart_crops('fixture',chart,20)
        phrases=[r for r in rows if r['line']>=0]
        self.assertLessEqual(phrases[0]['right']/16000,chart['phrases'][1]['start'])
        self.assertGreaterEqual(phrases[1]['left']/16000,chart['phrases'][0]['end'])
        gaps=[r for r in rows if r['line']==-1]
        self.assertTrue(any(r['left']/16000>=3.5 and r['right']/16000<=14 for r in gaps))
        self.assertTrue(all('not_' in r['label_status'] for r in rows))

    def test_reject_stale_synthetic_or_overclaimed_report(self):
        valid={'method':'owner_chat_report_after_listening','review_manifest_sha256':'fixture',
               'song_level_spotcheck_result':'provisionally_positive','song_ids':['a','b','c'],
               'owner_statement':'All three seem good','whole_song_accuracy_certified':False}
        check_owner_report(valid,'fixture',['a','b','c'])
        for key,value in [('method','browser_qa'),('review_manifest_sha256','stale'),
                          ('song_ids',['a']),('whole_song_accuracy_certified',True)]:
            with self.assertRaises(ValueError): check_owner_report({**valid,key:value},'fixture',['a','b','c'])


if __name__=='__main__': unittest.main()
