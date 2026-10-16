"""Fetch only fixed selected members of pinned public uncompressed TARs.

The direct official mirrors returned503. The public HF repack keeps full songs
as Opus. Its old chunk_nr metadata is NOT an archive index. Inspect TAR headers
with bounded HTTP ranges, retain a resumable index, and fetch selected bodies
only. Never download a complete archive or extract arbitrary archive paths.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import threading
from time import time, sleep
import wave

import requests
from prepare_muljam import HERE, atomic_json as write_atomic, sha256, ffmpeg
from inspect_muljam_mirror import PIN, BASE

HEADER_CAP = 128*1024**2
AUDIO_CAP = 512*1024**2


def atomic_json(path, value):
    # Antivirus/OneDrive can briefly deny a replace on otherwise writable local
    # files. Preserve atomic replacement, with a bounded transient-lock retry.
    for attempt in range(5):
        try:
            return write_atomic(path,value)
        except PermissionError:
            if attempt == 4:
                raise
            sleep(.05*2**attempt)


class Budget:
    def __init__(self, path, deadline):
        self.path, self.deadline = path, deadline
        self.lock = threading.Lock()
        self.cancelled = threading.Event()
        self.state = json.loads(path.read_text()) if path.exists() else {'schema':1, 'header_bytes':0, 'audio_bytes':0, 'requests':0}

    def received(self, count, audio=False):
        with self.lock:
            key = 'audio_bytes' if audio else 'header_bytes'
            self.state[key] += count
            self.state['requests'] += 1
            atomic_json(self.path, self.state)
            if self.state[key] > (AUDIO_CAP if audio else HEADER_CAP):
                raise ValueError(f'{key} resource cap exceeded')
        self.check()

    def check(self):
        if self.cancelled.is_set():
            raise InterruptedError('Another acquisition worker failed; checkpoint retained')
        if time() >= self.deadline:
            raise TimeoutError('Bounded acquisition/work deadline')
        if shutil.disk_usage(self.path.parent).free < 3*1024**3:
            raise OSError('Less than3GiB free')


class Archive:
    def __init__(self, split, number, directory, budget):
        self.url = BASE+f'data/{split}/{number}.tar'
        self.path = directory/f'{split}-{number}.json'
        self.budget = budget
        self.session = requests.Session()
        self.fast_url = None
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {'url':self.url, 'members':[], 'offset':0, 'complete':False}

    def get(self, offset, size, audio=False):
        self.budget.check()
        if not 0 <= offset < 8*1024**3 or not 0 < size <= 16*1024**2:
            raise ValueError('Unexpected archive range bound')
        for attempt in range(3):
            url = self.fast_url or self.url+f'?download=true&range={offset}-{offset+size-1}'
            try:
                with self.session.get(url, headers={'Range':f'bytes={offset}-{offset+size-1}', 'Accept-Encoding':'identity'}, timeout=(15,45), stream=True) as response:
                    response.raise_for_status()
                    expected = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range',''))
                    if response.status_code != 206 or not expected or tuple(map(int, expected.groups()[:2])) != (offset, offset+size-1):
                        raise ValueError('Server did not honor exact bounded byte range')
                    if self.state.get('etag') and self.state['etag'] != response.headers.get('ETag'):
                        raise ValueError('Pinned archive ETag changed')
                    content = bytearray()
                    for chunk in response.iter_content(128*1024):
                        self.budget.received(len(chunk), audio)
                        content.extend(chunk)
                        if len(content) > size:
                            raise ValueError('Oversized range response')
                    if len(content) != size:
                        raise ValueError('Truncated range response')
                    self.fast_url = response.url
                    self.state['archive_bytes'] = int(expected.group(3))
                    self.state['etag'] = response.headers.get('ETag')
                    return bytes(content)
            except (requests.RequestException, ValueError) as error:
                self.fast_url = None
                if attempt == 2:
                    raise
                if isinstance(error,requests.RequestException):
                    sleep(1+attempt)
        raise AssertionError('Unreachable')

    def next(self):
        if self.state['complete']:
            return None
        offset = self.state['offset']
        # PAX headers precede every audio member in this repack. Request header
        # blocks only, skipping audio by its checked declared length.
        # One range normally contains PAX header+one metadata block+the next
        # file header, all1536bytes. This avoids a separate round trip per PAX
        # record without fetching any complete unselected audio body.
        available = self.state.get('archive_bytes',offset+1536)-offset
        if available < 512:
            raise ValueError('Missing TAR terminator')
        block = self.get(offset,min(1536,available))
        header = block[:512]
        if header == bytes(512):
            self.state['complete'] = True
            atomic_json(self.path, self.state)
            return None
        info = tarfile.TarInfo.frombuf(header, 'utf-8', 'surrogateescape')
        if not 0 <= info.size <= 256*1024**2:
            raise ValueError('Unexpected member size')
        advance = 512+((info.size+511)//512)*512
        if info.type in (tarfile.XHDTYPE,tarfile.XGLTYPE) and advance+512 <= len(block):
            offset += advance
            info = tarfile.TarInfo.frombuf(block[advance:advance+512], 'utf-8', 'surrogateescape')
            if not 0 <= info.size <= 256*1024**2:
                raise ValueError('Unexpected post-PAX member size')
        self.state['offset'] = offset+512+((info.size+511)//512)*512
        if info.isreg():
            name = Path(info.name).name
            if not re.fullmatch(r'\d+\.opus', name):
                raise ValueError('Unexpected audio archive member')
            member = {'track_id':int(name[:-5]), 'offset':offset+512, 'bytes':info.size, 'name':name}
            if any(row['track_id'] == member['track_id'] for row in self.state['members']):
                raise ValueError('Duplicate archive identity')
            self.state['members'].append(member)
        elif info.type not in (tarfile.XHDTYPE, tarfile.XGLTYPE, tarfile.DIRTYPE):
            raise ValueError('Unexpected TAR extension; no blind path extraction')
        atomic_json(self.path, self.state)
        return self.state['members'][-1] if info.isreg() else {}

    def first(self):
        while not self.state['members'] and not self.state['complete']:
            self.next()
        return self.state['members'][0] if self.state['members'] else None

    def scan(self):
        try:
            while not self.state['complete']:
                self.next()
            return self.state
        except Exception as error:
            if not isinstance(error,InterruptedError):
                print(json.dumps({'archive_failure':self.path.name,'offset':self.state['offset'],
                                  'error':f'{type(error).__name__}: {error}'}),flush=True)
            self.budget.cancelled.set()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', type=Path, default=HERE/'results/muljam-cohort-v1')
    parser.add_argument('--deadline', type=float, required=True)
    parser.add_argument('--probe-only', action='store_true')
    args = parser.parse_args()
    output = args.cohort.resolve()
    directory = output/'mirror'
    index = directory/'indexes'
    index.mkdir(exist_ok=True)
    selection = json.loads((output/'selection.json').read_text())
    budget = Budget(directory/'network.json', min(args.deadline,time()+2400))
    rows, positions, split_for = {}, {}, {}
    for split, file in [('train','train.tsv'),('val','valid.tsv')]:
        values = list(csv.DictReader((directory/file).open(encoding='utf-8'),delimiter='\t'))
        rows[split] = values
        positions[split] = {int(row['id']):i for i,row in enumerate(values)}
        split_for.update({identity:split for identity in positions[split]})
    archives = {(split,number):Archive(split,number,index,budget) for split,maximum in [('train',200),('val',22)] for number in range(maximum)}
    anchors = {}
    # Independent I/O workers only; there is no model job or second agent.
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {pool.submit(archive.first): key for key,archive in archives.items()}
        for task in as_completed(jobs):
            key = jobs[task]
            member = task.result()
            if not member or member['track_id'] not in positions[key[0]]:
                raise ValueError('Archive does not match pinned split identities')
            anchors[key] = positions[key[0]][member['track_id']]
    atomic_json(directory/'anchors.json', {'pin':PIN, 'anchors':[{ 'split':split,'archive':number,'first_row':position} for (split,number),position in sorted(anchors.items())]})
    if args.probe_only:
        print(json.dumps({'status':'anchors_ready','archives':len(anchors),'network':budget.state}), flush=True)
        return
    wanted = {row['track_id']:row for row in selection['songs']}
    located = {}
    for radius in range(5):
        pending = set()
        for identity in wanted.keys()-located.keys():
            split = split_for[identity]
            position = positions[split][identity]
            keys = sorted((key for key in archives if key[0]==split), key=lambda key:abs(anchors[key]-position))
            pending.update(keys[:min(len(keys),2+radius*2)])
        pending = {key for key in pending if not archives[key].state['complete']}
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = {pool.submit(archives[key].scan):key for key in sorted(pending)}
            for task in as_completed(jobs):
                key = jobs[task]
                state = task.result()
                print(json.dumps({'indexed_archive':list(key),'members':len(state['members']),'network':budget.state}), flush=True)
        for key,archive in archives.items():
            for member in archive.state['members']:
                identity = member['track_id']
                if identity in wanted:
                    if identity in located and located[identity][0] != key:
                        raise ValueError('Same track occurs in multiple mirror archives')
                    located[identity] = key, member
        if set(located) == set(wanted):
            break
    if set(located) != set(wanted):
        raise ValueError(f'Bounded archive search missing fixed identities: {sorted(wanted.keys()-located.keys())}')
    # No archive order inference is trusted: exact member identity must be found.
    receipts_path = directory/'audio-receipts.json'
    receipts = json.loads(receipts_path.read_text()) if receipts_path.exists() else {'schema':1,'pin':PIN,'selection_sha256':sha256(output/'selection.json'),'songs':{}}
    if receipts['selection_sha256'] != sha256(output/'selection.json'):
        raise ValueError('Cohort changed')
    for identity, row in wanted.items():
        key,member = located[identity]
        destination = output/'audio'/row['id']
        destination.mkdir(parents=True,exist_ok=True)
        audio, wav = destination/'audio.opus', destination/'audio.wav'
        previous = receipts['songs'].get(row['id'])
        trusted_audio = previous and audio.exists() and sha256(audio) == previous['opus_sha256']
        if trusted_audio and wav.exists() and sha256(wav) == previous.get('wav_sha256'):
            continue
        if (audio.exists() and not trusted_audio) or wav.exists():
            raise FileExistsError('Preserve incomplete/unreceipted track before retry')
        if not trusted_audio:
            data = archives[key].get(member['offset'],member['bytes'],audio=True)
            temporary = audio.with_suffix('.opus.partial')
            if temporary.exists(): raise FileExistsError('Uncommitted selected audio payload exists')
            temporary.write_bytes(data)
            temporary.replace(audio)
        receipt = previous if trusted_audio else {'archive_url':archives[key].url,'archive_etag':archives[key].state['etag'],**member,'opus_sha256':sha256(audio)}
        receipts['songs'][row['id']] = receipt
        atomic_json(receipts_path,receipts)
        subprocess.run([ffmpeg(),'-hide_banner','-loglevel','error','-i',str(audio),'-ar','16000','-ac','1',str(wav)],check=True,timeout=90)
        with wave.open(str(wav),'rb') as handle:
            duration = handle.getnframes()/handle.getframerate()
            if abs(duration-row['duration']) > 2 or handle.getsampwidth()!=2:
                raise ValueError('Mirror audio duration/format mismatch')
        receipt.update(wav_sha256=sha256(wav),wav_bytes=wav.stat().st_size,decoded_duration=duration)
        (destination/'lyrics.txt').write_text(row['lyrics'],encoding='utf-8',newline='\n')
        atomic_json(destination/'attribution.json',{key:row[key] for key in ('track_id','artist','title','audio_url','license')})
        atomic_json(receipts_path,receipts)
        print(json.dumps({'fetched':row['id'],'completed':len(receipts['songs']),'network':budget.state}),flush=True)
    receipts.update(status='complete',network=budget.state)
    atomic_json(receipts_path,receipts)


if __name__ == '__main__':
    main()
