import http.client
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from local_sync.core import Manager,identity,atomic
from local_sync.server import make_server
from local_sync.legacy import restore_lines


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.manager = Manager(Path(self.temp.name),lambda session:[{"text":"hello","start":.2,"end":1.7}])
        self.track = {"key":"track-one","duration":2.}

    def tearDown(self):
        self.temp.cleanup()

    def create(self):
        return self.manager.get(self.manager.create(self.track,["hello"])["id"])

    def test_pause_seek_gap_and_partial_start_never_promote(self):
        for position,paused,sequence in [(1.,True,0),(8.,False,0),(1.,False,1)]:
            session = self.create()
            self.assertEqual(session.accept(bytes(32000),sequence,position,paused)["status"],"plain")
            self.assertEqual(self.manager.finish(session.id)["status"],"plain")
        track = {"key":"long","duration":20.}
        session = self.manager.get(self.manager.create(track,["hello"])["id"])
        self.assertEqual(session.accept(bytes(32000),0,5.,False)["status"],"plain")

    def test_complete_capture_generates_exact_track_cache(self):
        session = self.create()
        session.accept(bytes(32000),0,1.,False)
        session.accept(bytes(32000),1,2.,True)
        self.assertEqual(session.status,"ready_to_align")
        self.manager.finish(session.id)
        deadline = time.monotonic()+2
        while self.manager.active_job is not None and time.monotonic()<deadline:
            time.sleep(.01)
        cached = self.manager.create(self.track,["hello"])
        self.assertEqual(cached["status"],"cached")
        self.assertEqual(cached["timings"][0]["start"],.2)
        self.assertNotEqual(identity(self.track,["hello"]),identity(self.track,["different"]))
        self.assertEqual(self.manager.create({**self.track,"key":"other"},["hello"])["status"],"recording")

    def test_corrupt_cache_falls_back_to_learning(self):
        key = identity(self.track,["hello"])
        atomic(Path(self.temp.name)/"cache"/(key+".json"),{"schema":1,"key":key,"segments":[{"text":"hello","start":1.,"end":.5}]})
        self.assertEqual(self.create().status,"recording")

    def test_cache_lookup_never_creates_or_cancels_a_recording(self):
        session = self.create()
        before = sorted(p.name for p in (Path(self.temp.name)/'jobs').iterdir())
        self.assertEqual(self.manager.lookup(self.track,['hello'])['status'],'plain')
        self.assertEqual(session.status,'recording')
        self.assertEqual(before,sorted(p.name for p in (Path(self.temp.name)/'jobs').iterdir()))
        key = identity(self.track,['hello'])
        atomic(Path(self.temp.name)/'cache'/(key+'.json'),{'schema':1,'key':key,
            'segments':[{'text':'hello','start':.2,'end':1.7}]})
        self.assertEqual(self.manager.lookup(self.track,['hello'])['status'],'cached')
        self.assertEqual(self.manager.lookup(self.track,['different'])['status'],'plain')
        self.assertEqual(session.status,'recording')
        self.assertEqual(len(self.manager.sessions),1)

    def test_natural_end_without_pause_completes_but_a_seek_to_end_fails(self):
        session = self.create()
        session.accept(bytes(32000),0,1.,False)
        session.accept(bytes(32000),1,2.,False)
        self.assertEqual(session.status,"ready_to_align")
        track = {"key":"longer","duration":20.}
        session = self.manager.get(self.manager.create(track,["hello"])["id"])
        session.accept(bytes(32000),0,1.,False)
        self.assertEqual(session.accept(bytes(32000),1,20.,False)["status"],"plain")
        self.assertTrue((session.directory/"capture-failure.json").is_file())

    def test_cache_only_mode_serves_saved_timings_and_never_records_on_a_miss(self):
        state = Path(self.temp.name)
        manager = Manager(state, capture_enabled=False)
        missing = manager.create(self.track, ["hello"])
        self.assertEqual(missing["status"], "plain")
        self.assertIn("saved timings only", missing["reason"])
        self.assertFalse((state/"jobs").exists())
        self.assertFalse(manager.sessions)
        key = identity(self.track, ["hello"])
        atomic(state/"cache"/(key+".json"), {"schema":1,"key":key,
            "segments":[{"text":"hello","start":.2,"end":1.7}]})
        before = (state/"cache"/(key+".json")).read_bytes()
        self.assertEqual(manager.lookup(self.track, ["hello"])["status"], "cached")
        cached = manager.create(self.track, ["hello"])
        self.assertEqual(cached["status"], "cached")
        self.assertEqual(cached["recorded_seconds"], 0)
        self.assertFalse((state/"jobs").exists())
        self.assertEqual((state/"cache"/(key+".json")).read_bytes(), before)

    def test_cache_lookup_tolerates_observed_duration_jitter_but_not_other_versions(self):
        original = {**self.track,'duration':228.346}
        key = identity(original,['hello'])
        path = Path(self.temp.name)/'cache'/(key+'.json')
        atomic(path,{'schema':1,'key':key,'track':original,
            'segments':[{'text':'hello','start':.2,'end':1.7}]})
        before = path.read_bytes()
        self.assertEqual(self.manager.lookup({**original,'duration':228.394},['hello'])['status'],'cached')
        self.assertEqual(self.manager.lookup({**original,'duration':228.447},['hello'])['status'],'plain')
        self.assertEqual(self.manager.lookup({**original,'key':'other version','duration':228.394},['hello'])['status'],'plain')
        self.assertEqual(self.manager.lookup({**original,'duration':228.394},['different lyrics'])['status'],'plain')
        self.assertEqual(path.read_bytes(),before)
        self.assertFalse((Path(self.temp.name)/'jobs').exists())

    def test_duration_neighbor_search_uses_the_existing_float_rounding_rule(self):
        original = {**self.track,'duration':2.246}
        key = identity(original,['hello'])
        atomic(Path(self.temp.name)/'cache'/(key+'.json'),{'schema':1,'key':key,'track':original,
            'segments':[{'text':'hello','start':.2,'end':1.7}]})
        self.assertEqual(self.manager.lookup({**original,'duration':2.15},['hello'])['status'],'cached')

    def test_partial_boundary_packet_is_kept_and_model_input_excludes_next_track(self):
        import wave
        track = {"key":"fractional","duration":2.25}
        session = self.manager.get(self.manager.create(track,["hello"])["id"])
        session.accept(bytes(32000),0,1.,False)
        session.accept(bytes(32000),1,2.,False)
        session.accept(bytes(16000),2,2.25,False)
        self.assertEqual(session.status,"ready_to_align")
        self.manager.finish(session.id)
        deadline = time.monotonic()+2
        while self.manager.active_job is not None and time.monotonic()<deadline: time.sleep(.01)
        self.assertEqual(session.samples,40000)
        with wave.open(str(session.directory/"audio.wav")) as audio:
            self.assertEqual(audio.getnframes(),36000)
        self.assertEqual(len((session.directory/"capture-events.jsonl").read_text().splitlines()),3)

    def test_legacy_spacing_is_restored_but_word_changes_are_rejected(self):
        segments = [{"text":"Headshoulders","start":1.,"end":2.}]
        self.assertEqual(restore_lines(segments,["Head shoulders"])[0]["text"],"Head shoulders")
        with self.assertRaises(ValueError):
            restore_lines(segments,["Head and shoulders"])

    def test_http_rejects_missing_key_and_web_origin(self):
        server = make_server(self.manager,"x"*32,0)
        thread = threading.Thread(target=server.serve_forever,daemon=True); thread.start()
        try:
            connection = http.client.HTTPConnection("127.0.0.1",server.server_port)
            connection.request("POST","/sessions",body=b'{}')
            self.assertEqual(connection.getresponse().status,401)
            connection.close()
            connection = http.client.HTTPConnection("127.0.0.1",server.server_port)
            connection.request("GET","/health",headers={"Origin":"https://example.com"})
            self.assertEqual(connection.getresponse().status,403)
            connection.close()
            connection = http.client.HTTPConnection("127.0.0.1",server.server_port)
            connection.request("GET","/health")
            response = connection.getresponse()
            self.assertEqual(json.loads(response.read())["protocol"],1)
            connection.close()
            connection = http.client.HTTPConnection("127.0.0.1",server.server_port)
            connection.request("POST","/cache",body=json.dumps({"track":self.track,"lines":["hello"]}),
                               headers={"X-Spotifixer-Key":"x"*32,"Content-Type":"application/json"})
            response = connection.getresponse()
            self.assertEqual(response.status,200)
            self.assertEqual(json.loads(response.read())["status"],"plain")
            self.assertFalse(self.manager.sessions)
            connection.close()
        finally:
            server.shutdown(); server.server_close(); thread.join()


if __name__ == "__main__":
    unittest.main()
