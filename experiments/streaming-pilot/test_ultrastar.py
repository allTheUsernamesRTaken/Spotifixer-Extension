import unittest
from ultrastar import parse,snippets


class SuppliedTimingContracts(unittest.TestCase):
    def test_independent_clock_and_syllable_join(self):
        chart=parse('#TITLE:Test\n#ARTIST:Fixture\n#BPM:120\n#GAP:2000\n: 0 2 0 Hel\n: 2 2 0 lo\n: 4 4 0  world\n- 9\nE\n')
        self.assertEqual(chart['phrases'][0]['text'],'Hello world')
        self.assertEqual(chart['phrases'][0]['start'],2)
        # 120 BPM => 0.5 s per quarter-note, four ticks => 0.5 s.
        self.assertEqual(chart['phrases'][0]['end'],3)
        self.assertEqual(chart['phrases'][0]['words'][0]['end'],2.5)

    def test_supplied_end_does_not_fill_instrumental_gap(self):
        chart=parse('#TITLE:T\n#ARTIST:A\n#BPM:100\n: 0 4 0 one\n- 8\n: 100 4 0 two\nE')
        self.assertAlmostEqual(chart['phrases'][0]['end'],.6)
        self.assertAlmostEqual(chart['phrases'][1]['start'],15)

    def test_reject_unsupported_or_invalid_modes(self):
        prefix='#TITLE:T\n#ARTIST:A\n#BPM:100\n'
        for body in ('#RELATIVE:YES\n: 0 1 0 a','B 10 120\n: 0 1 0 a','P2\n: 0 1 0 a',': 0 0 0 a',': -10 1 0 a'):
            with self.assertRaises(ValueError): parse(prefix+body)

    def test_melisma_retains_end_without_extra_text(self):
        chart=parse('#TITLE:T\n#ARTIST:A\n#BPM:100\n: 0 2 0 hold\n: 2 6 0 ~\nE')
        self.assertEqual(chart['phrases'][0]['text'],'hold')
        self.assertAlmostEqual(chart['phrases'][0]['end'],1.2)


if __name__=='__main__': unittest.main()
