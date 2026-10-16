"""Durable complete-capture recovery and bounded single-worker alignment."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from local_sync.core import Manager


def wait_for(predicate, seconds=3):
    deadline = time.monotonic()+seconds
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.01)
    raise AssertionError('Timed out waiting for owned test work')


def completed(manager, key):
    session = manager.get(manager.create({'key':key, 'duration':2.}, ['hello'])['id'])
    session.accept(bytes(32000), 0, 1., False)
    session.accept(bytes(32000), 1, 2., False)
    return session


def interrupted(state):
    code = '''
from pathlib import Path
import sys,time
from local_sync.core import Manager
state=Path(sys.argv[1])
def align(session):
    (state/'worker-started').write_text(session.id)
    time.sleep(30)
    return [{'text':'hello','start':.2,'end':1.7}]
manager=Manager(state,align)
session=manager.get(manager.create({'key':'interrupted','duration':2.},['hello'])['id'])
session.accept(bytes(32000),0,1.,False)
session.accept(bytes(32000),1,2.,False)
manager.finish(session.id)
time.sleep(30)
'''
    process = subprocess.Popen([getattr(sys, '_base_executable', sys.executable), '-S', '-c', code, str(state)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        wait_for(lambda: (state/'worker-started').exists())
    finally:
        process.kill()
        _, errors = process.communicate(timeout=5)
    if errors:
        raise AssertionError(errors.decode())


class RecoveryTests(unittest.TestCase):
    def test_only_one_worker_and_two_waiting_completions(self):
        with tempfile.TemporaryDirectory() as name:
            release = threading.Event()
            started = []
            busy = 0
            peak = 0
            def align(session):
                nonlocal busy, peak
                busy += 1; peak = max(peak, busy); started.append(session.track['key'])
                release.wait(3)
                busy -= 1
                return [{'text':'hello','start':.2,'end':1.7}]
            manager = Manager(Path(name), align)
            try:
                first = completed(manager, 'one'); manager.finish(first.id)
                wait_for(lambda: bool(started))
                second = completed(manager, 'two')
                self.assertEqual(manager.finish(second.id)['status'], 'queued')
                self.assertEqual(manager.finish(second.id)['status'], 'queued')
                third = completed(manager, 'three')
                self.assertEqual(manager.finish(third.id)['status'], 'queued')
                fourth = completed(manager, 'four')
                self.assertEqual(manager.finish(fourth.id)['status'], 'plain')
                self.assertIn('queue', fourth.reason.lower())
            finally:
                release.set()
                wait_for(lambda: manager.active_job is None)
            self.assertEqual(started, ['one', 'two', 'three'])
            self.assertEqual(peak, 1)
            self.assertEqual(second.status, 'cached')
            self.assertEqual(json.loads((Path(name)/'alignment-queue.json').read_text())['pending'], [])

    def test_actual_process_interruption_resumes_exact_recording_once(self):
        with tempfile.TemporaryDirectory() as name:
            state = Path(name)
            interrupted(state)
            ledger = json.loads((state/'alignment-queue.json').read_text())
            directory = state/'jobs'/ledger['pending'][0]['directory']
            before = (directory/'audio.pcm').read_bytes()
            seen = []
            def align(session):
                seen.append((session.track['key'], session.samples, session.offset))
                return [{'text':'hello','start':.2,'end':1.7}]
            manager = Manager(state, align)
            self.assertEqual(manager.resume()['resumed'], 1)
            manager.resume()
            wait_for(lambda: manager.active_job is None)
            self.assertEqual(seen, [('interrupted', 32000, 0.)])
            self.assertEqual((directory/'audio.pcm').read_bytes(), before)
            self.assertEqual(manager.lookup({'key':'interrupted','duration':2.}, ['hello'])['status'], 'cached')
            self.assertEqual(Manager(state, align).resume()['resumed'], 0)

    def test_modified_recording_and_partial_capture_never_resume(self):
        with tempfile.TemporaryDirectory() as name:
            state = Path(name)
            interrupted(state)
            ledger = json.loads((state/'alignment-queue.json').read_text())
            directory = state/'jobs'/ledger['pending'][0]['directory']
            (directory/'audio.pcm').write_bytes(b'bad')
            calls = []
            manager = Manager(state, lambda session: calls.append(session))
            self.assertEqual(manager.resume()['rejected'], 1)
            self.assertFalse(calls)
            self.assertFalse(manager.sessions)

    def test_cache_only_and_historical_jobs_do_not_start_alignment(self):
        with tempfile.TemporaryDirectory() as name:
            state = Path(name)
            interrupted(state)
            ledger = (state/'alignment-queue.json').read_bytes()
            manager = Manager(state, capture_enabled=False)
            self.assertEqual(manager.resume()['resumed'], 0)
            self.assertEqual((state/'alignment-queue.json').read_bytes(), ledger)
            # A historical finished capture without a new queue entry is not
            # automatically enrolled for recovery.
            (state/'alignment-queue.json').unlink()
            calls = []
            self.assertEqual(Manager(state, lambda session: calls.append(session)).resume()['resumed'], 0)
            self.assertFalse(calls)

    def test_malformed_ledger_and_path_traversal_fail_closed(self):
        with tempfile.TemporaryDirectory() as name:
            state = Path(name)
            for value in ([], {'schema':1,'pending':[{'directory':'../outside','attempts':0}]},
                          {'schema':1,'pending':[{'directory':'a'*24,'attempts':3}]}):
                (state/'alignment-queue.json').write_text(json.dumps(value))
                calls = []
                result = Manager(state, lambda session: calls.append(session)).resume()
                self.assertEqual(result, {'resumed':0,'rejected':1})
                self.assertFalse(calls)

    def test_retry_preserves_partial_model_input_and_attempt_directory(self):
        with tempfile.TemporaryDirectory() as name:
            state = Path(name)
            interrupted(state)
            directory = next((state/'jobs').iterdir())
            (directory/'audio.wav').write_bytes(b'partial interrupted WAV')
            (directory/'alignment').mkdir()
            seen = []
            def align(session):
                seen.append(session.model_audio.name)
                return [{'text':'hello','start':.2,'end':1.7}]
            manager = Manager(state, align)
            manager.resume()
            wait_for(lambda: manager.active_job is None)
            self.assertEqual(seen, ['audio-retry-1.wav'])
            self.assertEqual((directory/'audio.wav').read_bytes(), b'partial interrupted WAV')


if __name__ == '__main__':
    unittest.main()
