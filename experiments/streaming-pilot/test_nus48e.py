"""Human phone boundary markers, source clocks and unknown-label rejection."""
import unittest
import gzip
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import threading
import requests
from inventory_nus48e import fetch_bytes
import numpy as np
from nus48e import parse_annotations,label_centers,PHONES,CLASSES


class NusAnnotationContracts(unittest.TestCase):
    def test_zero_duration_word_markers_preserve_acoustic_intervals(self):
        rows=parse_annotations('\ufeff0 .1 sil\n.1 .2 aa\n.2 .2 sp\n.2 .25 t\n.25 .5 sil\n',.5)
        self.assertEqual(len(PHONES),39)
        self.assertEqual([r['phone'] for r in rows],['sil','AA','sp','T','sil'])
        self.assertEqual(sum(r['end']-r['start'] for r in rows),.5)

    def test_unsupported_annotations_are_not_silently_normalized_or_clipped(self):
        for text in ('0 1 ax','0 0 aa','0 .1 sp','-.1 .2 aa','0 nan aa','0 1 aa extra','0 1 sil'):
            with self.assertRaises(ValueError):parse_annotations(text,2.)
        with self.assertRaisesRegex(ValueError,'exceeds'):parse_annotations('0 2 aa',1.)
        rows=parse_annotations('0 .1 sil\n.2 .3 aa',1.)
        self.assertEqual(rows[1]['start'],.2)  # Unannotated gap stays unknown.

    def test_public_metadata_limits_apply_after_http_content_decoding(self):
        payload=b'0 .1 sil\n.1 .5 aa\n'*50
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                content=gzip.compress(payload)
                self.send_response(200);self.send_header('Content-Encoding','gzip')
                self.send_header('Content-Length',str(len(content)));self.end_headers();self.wfile.write(content)
            def log_message(self,*args):pass
        server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
        try:
            with requests.Session() as session:
                url=f'http://127.0.0.1:{server.server_address[1]}/'
                actual,_=fetch_bytes(session,url,len(payload));self.assertEqual(actual,payload)
                with self.assertRaisesRegex(ValueError,'large'):fetch_bytes(session,url,100)
                prefix,_=fetch_bytes(session,url,100,truncate=True);self.assertEqual(prefix,payload[:100])
        finally:server.shutdown();server.server_close();worker.join()

    def test_original_tiny_jitter_and_ambiguous_zero_phone_are_preserved_and_flagged(self):
        rows=parse_annotations('0 .2 aa\n.19996 .3 t\n.2 .2 sp\n.3 .3 v\n.3 .5 sil',.5)
        self.assertEqual(rows[1]['start'],.19996)
        self.assertIn('sub0.1ms_boundary_overlap_preserved',rows[1]['flags'])
        self.assertIn('word_marker_listed_after_later_phone',rows[2]['flags'])
        self.assertIn('zero_duration_phone_mask_neighborhood_before_training',rows[3]['flags'])

    def test_ambiguous_labels_are_excluded_rather_than_repaired_into_targets(self):
        rows=parse_annotations('0 .1 sil\n.1 .3 aa\n.2 .4 t\n.35 .35 sp\n.4 .4 v\n.4 .5 sil\n.6 .8 iy',.8)
        original=[dict(row) for row in rows]
        centers=np.array([.05,.15,.25,.35,.405,.45,.55,.65])
        labels,known=label_centers(rows,centers)
        np.testing.assert_array_equal(known,[True,True,False,True,False,True,False,True])
        np.testing.assert_array_equal(labels,[0,CLASSES.index('AA'),-100,CLASSES.index('T'),-100,0,-100,CLASSES.index('IY')])
        self.assertEqual(rows,original)
        # Acoustic overlap remains in the source; its frame center gets no loss.
        self.assertIn('overlapping_acoustic_intervals_mask_shared_centers',rows[2]['flags'])

    def test_nonzero_word_marker_is_unknown_instead_of_assumed_silence(self):
        rows=parse_annotations('0 .5 aa\n.2 .3 sp\n.5 .7 sil',.7)
        self.assertIn('nonzero_word_marker_unknown_acoustic_span',rows[1]['flags'])
        labels,known=label_centers(rows,[.1,.25,.4,.6])
        np.testing.assert_array_equal(known,[True,False,True,True])
        self.assertEqual(labels[1],-100)


if __name__=='__main__':unittest.main()
