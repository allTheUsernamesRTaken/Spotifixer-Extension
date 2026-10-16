"""Bounded capture sessions and exact-track/lyrics timestamp cache.

No timestamp reference is accepted. Only a near-complete uninterrupted recording
can become a cache entry. Pause/seek/gap failures retain plain lyrics.
"""
from dataclasses import dataclass,field
import hashlib
import json
import math
from pathlib import Path
import re
import secrets
import threading
import time
import wave

ROOT = Path(__file__).resolve().parents[1]
STATE = Path(__file__).resolve().parent / ".state"


def atomic(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,allow_nan=False,ensure_ascii=False),encoding="utf-8")
    tmp.replace(path)


def identity(track,lines):
    if (not isinstance(track,dict) or not isinstance(track.get("key"),str) or not 1 <= len(track["key"]) <= 512
        or not isinstance(lines,list) or not 1 <= len(lines) <= 500
        or any(not isinstance(line,str) or not 1 <= len(line) <= 500 for line in lines)):
        raise ValueError("Invalid track or lyric text")
    duration = track.get("duration")
    if type(duration) not in (int,float) or not math.isfinite(duration) or not 1 <= duration <= 1200:
        raise ValueError("A reliable song duration (up to 20 minutes) is required")
    return hashlib.sha256(json.dumps([track["key"],round(duration,1),lines],ensure_ascii=False).encode()).hexdigest()


def validate_segments(segments,lines,duration):
    if not isinstance(segments,list) or len(segments) != len(lines):
        raise ValueError("Incomplete timestamp cache")
    previous = -1.
    for segment,line in zip(segments,lines):
        if not isinstance(segment,dict):
            raise ValueError("Invalid timestamp cache line")
        start,end = segment.get("start"),segment.get("end")
        if segment.get("enabled") is False and start is None and end is None and segment.get("text")==line:
            continue
        if (segment.get("text") != line or type(start) not in (int,float) or type(end) not in (int,float)
            or not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end <= duration+.05
            or start < previous):
            raise ValueError("Invalid timestamp cache")
        previous = start
    return [{"text":s["text"],"start":s["start"],"end":s["end"],"enabled":s.get("enabled",True) is True} for s in segments]


@dataclass
class Session:
    track: dict
    lines: list
    directory: Path
    key: str
    id: str = field(default_factory=lambda:secrets.token_urlsafe(18))
    sequence: int = 0
    samples: int = 0
    alignment_samples: int = 0
    offset: float | None = None
    status: str = "recording"
    reason: str | None = None
    updated: float = field(default_factory=time.monotonic)
    last_position: float = 0.
    timings: list | None = None
    model_profile: str = "NUS structural support checks"
    attempts: int = 0

    def fail(self,reason):
        self.status,self.reason = "plain",reason
        receipt = self.directory/"capture-failure.json"
        if self.directory.is_dir() and not receipt.exists():
            atomic(receipt,{"reason":reason,"sequence":self.sequence,"samples":self.samples,
                            "position_offset":self.offset,"last_position":self.last_position})
        return self.summary()

    def summary(self):
        return {"id":self.id,"track_key":self.track["key"],"status":self.status,"reason":self.reason,
                "duration_seconds":self.track["duration"],
                "model_profile":self.model_profile,
                "recorded_seconds":self.samples/16000,"timings":self.timings,
                "mode":"completed-recording cache" if self.timings else "learning for a later listen"}

    def accept(self,pcm,sequence,position,paused):
        self.updated = time.monotonic()
        if self.status != "recording":
            return self.summary()
        with (self.directory/"capture-events.jsonl").open("a",encoding="utf-8") as trace:
            trace.write(json.dumps({"wall_time":time.time(),"sequence":sequence,
                "packet_bytes":len(pcm) if isinstance(pcm,bytes) else None,"samples_before":self.samples,
                "position":position if type(position) in (int,float) and math.isfinite(position) else None,
                "paused":paused,"offset_before":self.offset},allow_nan=False)+"\n")
        if (type(sequence) is not int or sequence != self.sequence or not isinstance(pcm,bytes)
            or not 0 < len(pcm) <= 32000 or len(pcm)%2):
            return self.fail("Audio gap detected. Restart the song to learn timestamps.")
        if type(position) not in (int,float) or not math.isfinite(position) or not 0 <= position <= self.track["duration"]+.5:
            return self.fail("Playback clock unavailable. Showing plain lyrics.")
        ending = self.samples/16000 + len(pcm)/32000
        candidate_offset = self.offset if self.offset is not None else position-ending
        # A real track transition need not pause playback. Require a full audio
        # span as well as the end position; seeking straight to the end cannot
        # turn a prefix (or paused silence) into a completed recording.
        near_end = (position >= self.track["duration"]-.1
                    and candidate_offset+ending >= self.track["duration"]-.1)
        if paused is not False and not near_end:
            return self.fail("Recording interrupted. Restart the song to learn timestamps.")
        if self.offset is None:
            self.offset = position-ending
            if not -2 <= self.offset <= .75:
                return self.fail("Start from the beginning to learn timestamps.")
        elif abs(self.offset+ending-position) > .65 and not near_end:
            return self.fail("Playback moved or paused. Restart the song to learn timestamps.")
        if ending > 1203:
            return self.fail("Recording limit reached. Showing plain lyrics.")
        with (self.directory/"audio.pcm").open("ab") as handle:
            handle.write(pcm)
        self.samples += len(pcm)//2
        self.sequence += 1
        self.last_position = position
        if near_end and self.offset+self.samples/16000 >= self.track["duration"]-.1:
            self.status = "ready_to_align"
            atomic(self.directory/"capture.json",{"samples":self.samples,"sample_rate":16000,
                   "position_offset":self.offset,"last_position":position,"status":self.status,
                   "pcm_sha256":hashlib.sha256((self.directory/"audio.pcm").read_bytes()).hexdigest()})
        return self.summary()


class Manager:
    def __init__(self,state=STATE,aligner=None,capture_enabled=True):
        self.state = Path(state)
        self.state.mkdir(parents=True,exist_ok=True)
        self.sessions = {}
        self.lock = threading.RLock()
        self.aligner = aligner
        self.capture_enabled = capture_enabled
        self.active_job = None
        self.pending = []
        self.resumed = False

    def _save_queue(self):
        ids = ([self.active_job] if self.active_job else [])+self.pending
        atomic(self.state/'alignment-queue.json', {'schema':1, 'pending':[
            {'directory':self.sessions[sid].directory.name, 'attempts':self.sessions[sid].attempts}
            for sid in ids]})

    def resume(self):
        """Enroll only this helper's explicit durable completions after owning its port/state."""
        result = {'resumed':0, 'rejected':0}
        with self.lock:
            if self.resumed or not self.capture_enabled or self.aligner is None:
                return result
            self.resumed = True
            path = self.state/'alignment-queue.json'
            if not path.is_file(): return result
            # Preserve the previous receipt even if a corrupt entry is rejected.
            if path.stat().st_size > 4096:
                return {**result, 'rejected':1}
            raw = path.read_bytes()
            (self.state/f'alignment-queue-before-recovery-{time.time_ns()}.json').write_bytes(raw)
            try:
                ledger = json.loads(raw)
                if not isinstance(ledger,dict) or ledger.get('schema') != 1 or not isinstance(ledger.get('pending'),list) or len(ledger['pending']) > 3:
                    raise ValueError('Invalid durable queue')
                seen = set()
                for entry in ledger['pending']:
                    try:
                        name,attempts = entry['directory'],entry['attempts']
                        if (not isinstance(name,str) or not re.fullmatch(r'[a-f0-9]{24}',name)
                            or name in seen or type(attempts) is not int or not 0 <= attempts < 3):
                            raise ValueError('Invalid or repeatedly interrupted job')
                        seen.add(name)
                        directory = self.state/'jobs'/name
                        if directory.resolve().parent != (self.state/'jobs').resolve():
                            raise ValueError('Job path leaves local recording directory')
                        for filename in ('session.json','capture.json','audio.pcm','lyrics.txt'):
                            if (directory/filename).resolve().parent != directory.resolve():
                                raise ValueError('Recording file leaves its job')
                        if any((directory/filename).stat().st_size > 300000 for filename in ('session.json','capture.json','lyrics.txt')):
                            raise ValueError('Oversized recording metadata')
                        metadata = json.loads((directory/'session.json').read_text(encoding='utf-8'))
                        capture = json.loads((directory/'capture.json').read_text(encoding='utf-8'))
                        key = identity(metadata['track'],metadata['lines'])
                        sid = metadata['id']
                        samples,offset,last = capture['samples'],capture['position_offset'],capture['last_position']
                        if (metadata.get('key') != key or not isinstance(sid,str) or not re.fullmatch(r'[A-Za-z0-9_-]{16,40}',sid)
                            or sid in self.sessions or type(samples) is not int or not 0 < samples <= 1203*16000
                            or type(offset) not in (int,float) or not math.isfinite(offset) or not -2 <= offset <= .75
                            or type(last) not in (int,float) or not math.isfinite(last)
                            or capture.get('sample_rate') != 16000 or capture.get('status') != 'ready_to_align'
                            or offset+samples/16000 < metadata['track']['duration']-.1
                            or last < metadata['track']['duration']-.1 or last > metadata['track']['duration']+.5
                            or (directory/'audio.pcm').stat().st_size != samples*2
                            or (directory/'lyrics.txt').read_text(encoding='utf-8') != '\n'.join(metadata['lines'])):
                            raise ValueError('Incomplete or mismatched recording')
                        with (directory/'audio.pcm').open('rb') as audio:
                            if hashlib.file_digest(audio,'sha256').hexdigest() != capture.get('pcm_sha256'):
                                raise ValueError('Recording checksum changed')
                        cached = self.lookup(metadata['track'],metadata['lines'])
                        if cached['status'] == 'cached': continue
                        session = Session(metadata['track'],metadata['lines'],directory,key,id=sid,
                                          samples=samples,offset=offset,last_position=last,status='queued',attempts=attempts)
                        self.sessions[sid] = session
                        self.pending.append(sid)
                        result['resumed'] += 1
                    except (ValueError,KeyError,TypeError,OSError):
                        result['rejected'] += 1
            except (ValueError,TypeError):
                result['rejected'] += 1
            self._save_queue()
            self._start_next()
        return result

    def lookup(self,track,lines):
        """Read a matching cache without creating, cancelling or recording a session."""
        key = identity(track,lines)
        result = {"track_key":track["key"],"duration_seconds":track["duration"],
                  "status":"plain","timings":None,"reason":None,"mode":"completed-recording cache lookup"}
        # The same Spotify music video reported 228.346 then 228.394 seconds.
        # Keep existing cache keys, but inspect only the two adjacent 100 ms bins.
        # Exact track/lyrics and the stored duration still have to agree.
        candidates = [key]
        for step in [-1,1]:
            duration = round(round(track['duration'],1)+step/10,1)
            if 1 <= duration <= 1200:
                adjacent = identity({**track,'duration':duration},lines)
                if adjacent not in candidates: candidates.append(adjacent)
        with self.lock:
            for candidate in candidates:
                cache = self.state/"cache"/(candidate+".json")
                if not cache.is_file(): continue
                try:
                    if cache.stat().st_size > 2*1024**2:
                        raise ValueError("Timestamp cache exceeds local bound")
                    entry = json.loads(cache.read_text(encoding="utf-8"))
                    if not isinstance(entry,dict) or entry.get("schema") != 1 or entry.get("key") != candidate:
                        raise ValueError("Stale cache format")
                    if candidate != key:
                        stored = entry.get('track')
                        if (not isinstance(stored,dict) or stored.get('key') != track['key']
                            or type(stored.get('duration')) not in (int,float) or not math.isfinite(stored['duration'])
                            or abs(stored['duration']-track['duration']) > .1+1e-8
                            or identity(stored,lines) != candidate):
                            continue
                    result["timings"] = validate_segments(entry["segments"],lines,track["duration"])
                    result["status"] = "cached"
                    result["reason"] = None
                    result["model_profile"] = entry.get("model_profile","NUS structural support checks")
                    break
                except (ValueError,KeyError,TypeError):
                    result["reason"] = "Timestamp cache needs rebuilding."
        return result

    def create(self,track,lines):
        key = identity(track,lines)
        with self.lock:
            # One capture owner; obsolete sessions cannot keep receiving audio.
            for session in self.sessions.values():
                if session.status in ("recording","ready_to_align"):
                    session.fail("Capture replaced by a new track or session.")
            for sid in list(self.sessions):
                if self.sessions[sid].status not in ('queued','aligning') and time.monotonic()-self.sessions[sid].updated > 600:
                    del self.sessions[sid]
            if len(self.sessions) >= 16:
                raise ValueError("Too many active sessions")
            session = Session(dict(track),list(lines),self.state/"jobs"/secrets.token_hex(12),key)
            cached = self.lookup(track,lines)
            if cached["status"] == "cached":
                session.timings,session.status = cached["timings"],"cached"
                session.model_profile = cached["model_profile"]
            else:
                session.reason = cached["reason"]
                if not self.capture_enabled:
                    session.fail("This helper serves saved timings only. Start the learning helper to record a new song.")
                    return session.summary()
            if session.status != "cached":
                recording_bytes = sum(path.stat().st_size for path in (self.state/"jobs").glob("*/audio.pcm"))
                if recording_bytes >= 1024**3:
                    session.fail("Local recording storage is full. Plain lyrics remain available.")
                if any(re.search(r"\d",line) or not re.search(r"[a-z]",line,re.I) for line in lines):
                    session.fail("This local aligner currently needs English lyrics without digits.")
                session.directory.mkdir(parents=True,exist_ok=False)
                (session.directory/"lyrics.txt").write_text("\n".join(lines),encoding="utf-8")
                atomic(session.directory/"session.json",{"track":track,"lines":lines,"key":key,"id":session.id})
            self.sessions[session.id] = session
            return session.summary()

    def get(self,sid):
        session = self.sessions.get(sid)
        if session is None:
            raise ValueError("Session expired. Restart sync.")
        return session

    def finish(self,sid):
        with self.lock:
            session = self.get(sid)
            if session.status in ("queued","aligning","cached"):
                return session.summary()
            if session.status != "ready_to_align":
                return session.fail("A complete uninterrupted playthrough is needed for timestamps.")
            if self.aligner is None:
                return session.fail("Local aligner is unavailable. Showing plain lyrics.")
            if len(self.pending) >= 2:
                return session.fail("Local alignment queue is full. Plain lyrics remain available.")
            session.status = "queued"
            session.reason = "Waiting for another recording to finish aligning." if self.active_job else None
            self.pending.append(sid)
            self._save_queue()
            self._start_next()
            return session.summary()

    def _start_next(self):
        # Caller owns the RLock. Durable order contains at most one active and
        # two waiting completions; never spawn competing model workers.
        if self.active_job is None and self.pending:
            sid = self.pending.pop(0)
            session = self.get(sid)
            self.active_job = sid
            session.status,session.reason = 'aligning',None
            session.attempts += 1
            self._save_queue()
            def work():
                try:
                    # A crashed writer may have left a partial WAV. Each attempt
                    # gets its own model input; raw received PCM is never changed.
                    session.alignment_samples = min(session.samples,max(1,math.ceil((session.track["duration"]-session.offset)*16000)))
                    pcm = (session.directory/'audio.pcm').read_bytes()[:session.alignment_samples*2]
                    audio_path = session.directory/('audio.wav' if session.attempts==1 else f'audio-retry-{session.attempts-1}.wav')
                    session.model_audio = audio_path
                    if audio_path.exists():
                        raise ValueError('Preserving an existing model input attempt')
                    else:
                        with wave.open(str(audio_path),"wb") as output:
                            output.setnchannels(1); output.setsampwidth(2); output.setframerate(16000)
                            output.writeframes(pcm)
                    segments = self.aligner(session)
                    # Map capture sample time to the Spotify playback clock.
                    shifted = [{"text":x["text"],"start":max(0.,x["start"]+session.offset) if x["start"] is not None else None,
                                "end":min(session.track["duration"],x["end"]+session.offset) if x["end"] is not None else None,
                                "enabled":x.get("enabled",True) and not (session.offset>.25 and x["start"]<.25)} for x in segments]
                    valid = validate_segments(shifted,session.lines,session.track["duration"])
                    if not any(line["enabled"] for line in valid):
                        raise ValueError("No supported line timings; keeping plain lyrics")
                    with self.lock:
                        atomic(self.state/"cache"/(session.key+".json"),{"schema":1,"key":session.key,
                               "track":session.track,"segments":valid,"model":"NUS AutoLyrixAlign",
                               "model_profile":session.model_profile,"created_at":time.time()})
                        session.timings,session.status = valid,"cached"
                except Exception as error:
                    with self.lock:
                        session.fail("Alignment failed. Plain lyrics remain available.")
                        atomic(session.directory/"failure.json",{"error":f"{type(error).__name__}: {error}"})
                finally:
                    with self.lock:
                        self.active_job = None
                        self._save_queue()
                        self._start_next()
            threading.Thread(target=work,name="local-completed-alignment",daemon=True).start()


def alignment_output(directory):
    """A retry never overwrites a previous inference attempt or its receipts."""
    for suffix in ('', '-retry-1', '-retry-2'):
        path = directory/('alignment'+suffix)
        if not path.exists() and not (directory/(path.name+'-config.json')).exists(): return path
    raise ValueError('Alignment retry limit reached')
