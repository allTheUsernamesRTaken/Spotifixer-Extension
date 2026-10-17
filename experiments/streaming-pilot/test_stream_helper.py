"""Real HTTP transport, CPU model and capture lifecycle; no accuracy claim."""
import http.client
import json
from pathlib import Path
import tempfile
import threading
from time import time
import unittest
from unittest.mock import patch
import torch
from mel_model import MelAcoustic
from serve_stream import StreamingManager,make_server,load_checkpoint
from data import sha256


class HelperContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(4);cls.model=MelAcoustic().eval()

    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory();self.state=Path(self.temporary.name)
        self.manager=StreamingManager(self.state,self.model,'own-test-checkpoint',time()+60)
        self.server=make_server(self.manager,'x'*32,0)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.track={'key':'fixed-song','duration':120.};self.lines=['take me home','take me home','different']

    def tearDown(self):self.server.shutdown();self.server.server_close();self.thread.join();self.temporary.cleanup()

    def request(self,path,body=None,headers=None):
        connection=http.client.HTTPConnection('127.0.0.1',self.server.server_port)
        connection.request('GET' if body is None else 'POST',path,body=body,
                           headers=headers if headers is not None else {'X-Spotifixer-Key':'x'*32})
        response=connection.getresponse();payload=json.loads(response.read());status=response.status;connection.close()
        return status,payload

    def create(self):
        status,result=self.request('/sessions',json.dumps({'track':self.track,'lines':self.lines,'mode':self.manager.mode}))
        self.assertEqual(status,200);return result

    def test_authenticated_mode_is_explicit_and_cache_never_created(self):
        status,health=self.request('/health');self.assertEqual(status,200)
        self.assertEqual(health['protocol'],2);self.assertEqual(health['mode'],'first-listen experimental')
        body=json.dumps({'track':self.track,'lines':self.lines})
        self.assertEqual(self.request('/sessions',body)[0],400)
        self.assertEqual(self.request('/sessions',body,headers={})[0],401)
        self.assertEqual(self.request('/health',headers={'Origin':'https://example.com'})[0],403)
        self.assertFalse(self.manager.sessions)
        session=self.create();self.assertIsNone(session['timings'])
        status,lookup=self.request('/cache',body)
        self.assertEqual(status,200);self.assertEqual(lookup['status'],'plain')
        self.assertFalse((self.state/'cache').exists())

    def test_actual_received_pcm_gap_pause_resume_and_replacement(self):
        created=self.create();sid=created['id'];directory=self.state/'jobs'/sid
        def packet(sequence,position,paused=0):
            status,result=self.request(f'/sessions/{sid}/pcm?sequence={sequence}&position={position}&paused={paused}',bytes(7680))
            self.assertEqual(status,200);return result
        first=packet(0,.24)
        self.assertEqual(first['mode'],self.manager.mode);self.assertAlmostEqual(first['prediction']['audio_endpoint'],.24)
        gap=packet(3,1.2);self.assertEqual(gap['last_reset'],'packet_gap')
        paused=packet(4,1.2,1);self.assertIsNone(paused['prediction'])
        resumed=packet(5,1.44);self.assertEqual(resumed['last_reset'],'resume')
        self.assertEqual((directory/'audio.pcm').stat().st_size,7680*3)
        self.assertEqual(len((directory/'events.jsonl').read_text().splitlines()),4)
        replaced=self.create();self.assertNotEqual(replaced['id'],sid)
        self.assertEqual(self.request(f'/sessions/{sid}/status')[0],400)
        self.assertTrue((directory/'finished.json').exists())
        status,ended=self.request(f"/sessions/{replaced['id']}/finish",b'')
        self.assertEqual(status,200);self.assertIsNone(ended['timings']);self.assertIsNone(ended['line_index'])
        self.assertFalse((self.state/'cache').exists())

    def test_invalid_audio_clears_session_without_saving_the_packet(self):
        created=self.create();sid=created['id']
        status,_=self.request(f'/sessions/{sid}/pcm?sequence=0&position=1&paused=0',bytes(32000))
        self.assertEqual(status,400)
        status,result=self.request(f'/sessions/{sid}/status')
        self.assertEqual(status,200);self.assertEqual(result['status'],'plain');self.assertIsNone(result['line_index'])
        self.assertFalse((self.state/'jobs'/sid/'audio.pcm').exists())

    def test_helper_loads_and_hashes_one_snapshot_when_training_replaces_source(self):
        source=self.state/'input.pt'
        torch.save({'model':self.model.state_dict(),'step':5,'contract':{'architecture':'mel'}},source)
        expected=sha256(source)
        from serve_stream import shutil
        copy=shutil.copyfile
        def replace_after_copy(original,destination):
            value=copy(original,destination)
            source.write_bytes(b'training later replaced the source')
            return value
        with patch('serve_stream.shutil.copyfile',side_effect=replace_after_copy):
            model,factory,digest,step=load_checkpoint(source,self.state)
        self.assertEqual(digest,expected);self.assertEqual(step,5);self.assertIsNone(factory)
        self.assertEqual(sha256(self.state/('checkpoint-'+expected[:16]+'.pt')),expected)
        torch.testing.assert_close(model.ctc.weight,self.model.ctc.weight)


if __name__=='__main__':unittest.main()
