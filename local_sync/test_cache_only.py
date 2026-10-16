"""Start the actual cache-only CLI with no model code or third-party packages."""
import http.client
import json
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from local_sync.core import atomic, identity


class CacheOnlyCLI(unittest.TestCase):
    def test_isolated_stdlib_helper_serves_cache_and_refuses_recording(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root/'local_sync'
            package.mkdir()
            for name in ['__init__.py','core.py','server.py','resources.py']:
                shutil.copyfile(Path(__file__).with_name(name), package/name)
            state = root/'state'
            state.mkdir()
            token = 'test-only-' + 'k'*32
            (state/'helper-key.txt').write_text(token)
            track, lines = {'key':'test-track','duration':2.}, ['test line']
            key = identity(track, lines)
            atomic(state/'cache'/(key+'.json'), {'schema':1,'key':key,
                'segments':[{'text':'test line','start':.2,'end':1.8}]})
            process = subprocess.Popen([sys.executable,'-S','-m','local_sync.server',
                '--state',str(state),'--port','0','--cache-only'],cwd=root,
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            ready = queue.Queue()
            threading.Thread(target=lambda:ready.put(process.stdout.readline()),daemon=True).start()
            try:
                message = ready.get(timeout=10)
                match = re.search(r'http://127\.0\.0\.1:(\d+)', message)
                self.assertIsNotNone(match, message)
                connection = http.client.HTTPConnection('127.0.0.1',int(match[1]),timeout=3)
                connection.request('GET','/health')
                self.assertFalse(json.loads(connection.getresponse().read())['learning_enabled'])
                connection.close()
                for endpoint, words, expected in [('/cache',lines,'cached'),('/sessions',['new song'],'plain')]:
                    connection = http.client.HTTPConnection('127.0.0.1',int(match[1]),timeout=3)
                    connection.request('POST',endpoint,json.dumps({'track':track,'lines':words}),
                        {'Content-Type':'application/json','X-Spotifixer-Key':token})
                    response = connection.getresponse()
                    self.assertEqual(response.status,200)
                    self.assertEqual(json.loads(response.read())['status'],expected)
                    connection.close()
                self.assertFalse((state/'jobs').exists())
                second = subprocess.run([sys.executable,'-S','-m','local_sync.server',
                    '--state',str(state),'--port','0','--cache-only'], cwd=root,
                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=10)
                self.assertNotEqual(second.returncode, 0)
                self.assertNotIn('Spotifixer local helper', second.stdout)
            finally:
                process.terminate()
                try: process.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill(); process.communicate(timeout=5)


if __name__ == '__main__':
    unittest.main()
