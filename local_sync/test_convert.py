import unittest
from local_sync.convert import convert_ctm,model_tokens


class Tests(unittest.TestCase):
    def test_upstream_apostrophe_expansion_preserves_original_display(self):
        result = convert_ctm(["I'm wastin' time"],[{"word":word,"start":i,"end":i+.5} for i,word in enumerate(["I'M","WASTING","TIME"])],4,vocabulary=set())
        self.assertEqual(result["segments"][0]["text"],"I'm wastin' time")
        self.assertEqual(result["normalizations"][0]["model_tokens"],["WASTING"])
        with self.assertRaises(ValueError):
            convert_ctm(["wastin'"],[{"word":"WASTED","start":0.,"end":1.}],2,vocabulary=set())

    def test_missing_header_timing_retains_line_and_abstains(self):
        result = convert_ctm(["(chorus)","hello"],[{"word":"HELLO","start":1.,"end":2.}],3,vocabulary=set())
        self.assertEqual(len(result["segments"]),2)
        self.assertFalse(result["segments"][0]["enabled"])
        self.assertIsNone(result["segments"][0]["start"])

    def test_oov_is_allowed_only_for_actual_unknown_target(self):
        row = {"word":"BREATH*","start":0.,"end":1.}
        with self.assertRaises(ValueError):
            convert_ctm(["hello"],[row],2,vocabulary={"HELLO"})
        result = convert_ctm(["strangeword"],[row],2,vocabulary={"HELLO"})
        self.assertEqual(result["unknown_words"][0]["word"],"STRANGEWORD")
        self.assertFalse(result["segments"][0]["enabled"])


if __name__ == "__main__":
    unittest.main()
