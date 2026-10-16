"""Actual HTTP range bytes: an audit must play the intended recording excerpt."""
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from serve_audit import RangeHandler


class QuietHandler(RangeHandler):
    def log_message(self,*args): pass


class RangeContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory=tempfile.TemporaryDirectory()
        cls.payload=bytes(range(256))*20
        (Path(cls.directory.name)/'audio.wav').write_bytes(cls.payload)
        cls.server=ThreadingHTTPServer(('127.0.0.1',0),partial(QuietHandler,directory=cls.directory.name))
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True);cls.thread.start()
        cls.url=f'http://127.0.0.1:{cls.server.server_port}/audio.wav'

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown();cls.server.server_close();cls.thread.join();cls.directory.cleanup()

    def test_complete_and_head(self):
        with urlopen(self.url) as result:
            self.assertEqual(result.status,200)
            self.assertEqual(result.headers['Accept-Ranges'],'bytes')
            self.assertEqual(result.read(),self.payload)
        with urlopen(Request(self.url,method='HEAD')) as result:
            self.assertEqual(int(result.headers['Content-Length']),len(self.payload))
            self.assertEqual(result.read(),b'')

    def test_mid_recording_exact_range(self):
        with urlopen(Request(self.url,headers={'Range':'bytes=700-999'})) as result:
            self.assertEqual(result.status,206)
            self.assertEqual(result.headers['Content-Range'],f'bytes 700-999/{len(self.payload)}')
            self.assertEqual(result.read(),self.payload[700:1000])

    def test_open_and_suffix_range(self):
        for value,expected in [('bytes=5000-',self.payload[5000:]),('bytes=-7',self.payload[-7:])]:
            with urlopen(Request(self.url,headers={'Range':value})) as result:
                self.assertEqual(result.status,206);self.assertEqual(result.read(),expected)

    def test_invalid_range(self):
        for value in ('bytes=9000-','bytes=8-2','bytes=-0','bytes=1-2,4-5','bytes=-'):
            with self.assertRaises(HTTPError) as context:
                urlopen(Request(self.url,headers={'Range':value}))
            self.assertEqual(context.exception.code,416)


if __name__=='__main__': unittest.main()
