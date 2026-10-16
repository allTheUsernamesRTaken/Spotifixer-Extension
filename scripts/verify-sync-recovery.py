"""Kill/restart the real stdlib helper during alignment of a saved tab capture."""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from local_sync.core import atomic


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def wait(predicate, seconds=30):
    until = time.monotonic()+seconds
    while time.monotonic() < until:
        result = predicate()
        if result:
            return result
        time.sleep(.05)
    raise TimeoutError('Owned recovery QA predicate timed out')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture', type=Path, required=True)
    p.add_argument('--deadline', type=float, required=True)
    args = p.parse_args()
    if time.time() >= args.deadline:
        raise TimeoutError('Work deadline expired')
    source = args.capture.resolve()
    capture = json.loads((source/'capture.json').read_text())
    assert capture['pcm_sha256'] == sha(source/'audio.pcm')
    state = ROOT/'local_sync/.state'/f'recovery-qa-{time.time_ns()}'
    directory = state/'jobs'/source.name
    directory.mkdir(parents=True, exist_ok=False)
    for name in ('session.json', 'capture.json', 'audio.pcm', 'lyrics.txt'):
        shutil.copyfile(source/name, directory/name)
    metadata = json.loads((directory/'session.json').read_text())
    atomic(state/'alignment-queue.json', {'schema':1,'pending':[{'directory':directory.name,'attempts':0}]})
    command = [getattr(sys, '_base_executable', sys.executable), '-S', '-m', 'local_sync.server',
        '--state', str(state), '--port', '0', '--aligner', 'archived',
        '--runtime', str(ROOT/'local_sync/.state/cpu-runtime-v2'),
        '--archive', str(ROOT/'local_sync/.state/lexicon-archive-v1'),
        '--ffmpeg', str(ROOT/'experiments/lyrics-alignment/.tools/ffmpeg/ffmpeg.exe'),
        '--deadline', str(args.deadline)]
    processes, handles = [], []
    def launch(number):
        log = (state/f'helper-{number}.log').open('w')
        handles.append(log)
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        processes.append(process)
        def port():
            if process.poll() is not None:
                raise RuntimeError((state/f'helper-{number}.log').read_text())
            match = re.search(r'http://127\.0\.0\.1:(\d+)', (state/f'helper-{number}.log').read_text())
            return int(match[1]) if match else None
        return process, wait(port)
    started = time.perf_counter()
    try:
        first, _ = launch(1)
        # The actual model child has started, rather than merely staging files.
        def inference_started():
            path = directory/'alignment/worker.log'
            return path.exists() and 'nnet3-align-compiled' in path.read_text(errors='replace')
        wait(inference_started, 45)
        first.kill(); first.wait(timeout=5)
        interrupted_files = {str(path.relative_to(directory)):sha(path) for path in directory.rglob('*')
                             if path.is_file() and path.name in ('audio.wav','alignment-config.json')}
        second, port = launch(2)
        key = (state/'helper-key.txt').read_text().strip()
        def cached():
            if second.poll() is not None:
                raise RuntimeError((state/'helper-2.log').read_text())
            connection = http.client.HTTPConnection('127.0.0.1',port,timeout=2)
            try:
                connection.request('POST','/cache',json.dumps({'track':metadata['track'],'lines':metadata['lines']}),
                    {'X-Spotifixer-Key':key,'Content-Type':'application/json'})
                response = connection.getresponse()
                result = json.loads(response.read())
                return result if response.status==200 and result['status']=='cached' else None
            finally:
                connection.close()
        result = wait(cached, 90)
        assert sha(directory/'audio.pcm') == capture['pcm_sha256']
        assert all(sha(directory/name)==digest for name,digest in interrupted_files.items())
        assert json.loads((state/'alignment-queue.json').read_text())['pending'] == []
        assert (directory/'alignment-retry-1/ctm').exists()
        expected = sha(source/'alignment/ctm')
        actual = sha(directory/'alignment-retry-1/ctm')
        assert actual == expected, 'Recovery changed the original recording alignment'
        receipt = {'passed':True, 'mode':'actual helper process killed during native NUS inference; saved real-tab CSD recording; resumed on restart',
            'state':str(state.relative_to(ROOT)), 'source_capture':str(source.relative_to(ROOT)),
            'elapsed_seconds':time.perf_counter()-started, 'source_pcm_sha256':capture['pcm_sha256'],
            'ctm_sha256':actual, 'ctm_matches_original':True, 'original_attempt_inputs_preserved':True,
            'cached_lines':len(result['timings']), 'site_packages_disabled':True,
            'source_sha256':sha(Path(__file__)), 'limits':'Controlled saved capture, not a new authenticated Spotify recording. No human reference timestamps.'}
        atomic(state/'receipt.json', receipt)
        print(json.dumps(receipt), flush=True)
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill(); process.wait(timeout=5)
        for handle in handles:
            handle.close()


if __name__ == '__main__':
    main()
