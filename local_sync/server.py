"""Local-only authenticated Spotifixer helper; standard-library HTTP transport.

Run from repo root with the existing lyrics-alignment Python: -m local_sync.server
Only explicit extension capture uploads audio to this loopback process. The
helper makes no external network request and never downloads models.
"""
import argparse
from functools import partial
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import threading
from urllib.parse import urlsplit,parse_qs
from .core import Manager,STATE


def make_server(manager,token,port=43128):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass

        def reply(self,status,value):
            payload = json.dumps(value,allow_nan=False).encode()
            self.send_response(status)
            origin = self.headers.get("Origin")
            if origin and re.fullmatch(r"chrome-extension://[a-z]{32}",origin):
                self.send_header("Access-Control-Allow-Origin",origin)
                self.send_header("Vary","Origin")
            self.send_header("Content-Type","application/json")
            self.send_header("Cache-Control","no-store")
            self.send_header("Content-Length",str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def check(self,authenticate=True):
            origin = self.headers.get("Origin")
            if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}" or (origin and not re.fullmatch(r"chrome-extension://[a-z]{32}",origin)):
                self.reply(403,{"error":"Only the local extension may use this helper."})
                return False
            if authenticate and not hmac.compare_digest(self.headers.get("X-Spotifixer-Key",""),token):
                self.reply(401,{"error":"Set the local helper key in the Spotifixer popup."})
                return False
            return True

        def do_OPTIONS(self):
            if not self.check(False): return
            self.send_response(204)
            if self.headers.get("Origin"):
                self.send_header("Access-Control-Allow-Origin",self.headers["Origin"])
            self.send_header("Access-Control-Allow-Methods","POST, GET, OPTIONS")
            self.send_header("Access-Control-Allow-Headers","X-Spotifixer-Key, Content-Type")
            self.end_headers()

        def do_GET(self):
            if not self.check(self.path != "/health"): return
            if self.path == "/health":
                self.reply(200,{"ok":True,"protocol":getattr(manager,"protocol",1),"mode":getattr(manager,"mode","completed-recording cache"),
                                "learning_enabled":manager.capture_enabled,"process_id":os.getpid()})
                return
            match = re.fullmatch(r"/sessions/([A-Za-z0-9_-]+)/status",self.path)
            if not match:
                self.reply(404,{"error":"Unknown endpoint"}); return
            try:
                with manager.lock:
                    self.reply(200,manager.get(match[1]).summary())
            except ValueError as error:
                self.reply(400,{"error":str(error)})

        def do_POST(self):
            if not self.check(): return
            try:
                length = int(self.headers.get("Content-Length","0"))
                if not 0 <= length <= 300000:
                    raise ValueError("Request too large")
                self.connection.settimeout(5)
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError("Truncated request")
                if self.path in ("/sessions","/cache"):
                    data = json.loads(body)
                    if (self.path == "/sessions" and data.get("mode","completed-recording cache")
                            != getattr(manager,"mode","completed-recording cache")):
                        raise ValueError("Start the local helper for the selected sync mode.")
                    result = manager.lookup(data["track"],data["lines"]) if self.path == "/cache" else manager.create(data["track"],data["lines"])
                else:
                    parsed = urlsplit(self.path)
                    match = re.fullmatch(r"/sessions/([A-Za-z0-9_-]+)/(pcm|finish|cancel)",parsed.path)
                    if not match: raise ValueError("Unknown endpoint")
                    sid,action = match.groups()
                    with manager.lock:
                        session = manager.get(sid)
                        if action == "finish":
                            result = manager.finish(sid)
                        elif action == "cancel":
                            result = session.fail("Recording stopped. Plain lyrics remain available.") if session.status == "recording" else session.summary()
                        else:
                            query = parse_qs(parsed.query,strict_parsing=True)
                            result = session.accept(body,int(query["sequence"][0]),float(query["position"][0]),query["paused"][0] != "0")
                self.reply(200,result)
            except (ValueError,KeyError,TypeError,json.JSONDecodeError) as error:
                self.reply(400,{"error":str(error)})
            except Exception:
                self.reply(500,{"error":"Local helper failed. Showing plain lyrics."})
    server = ThreadingHTTPServer(("127.0.0.1",port),Handler)
    server.daemon_threads = True
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=43128)
    parser.add_argument("--state",type=Path,default=STATE)
    parser.add_argument("--deadline",type=float)
    parser.add_argument("--aligner",choices=("auto","archived","indexed","legacy"),default="auto")
    parser.add_argument("--cache-only",action="store_true",help="Serve saved timings without model files or recording")
    parser.add_argument("--acoustic-outliers",action="store_true",help="Experimental fixed acoustic outlier abstention for new recordings")
    parser.add_argument("--runtime",type=Path,help="Verified local CPU runtime; inference does not invoke Singularity")
    parser.add_argument("--archive",type=Path,help="Prepared lossless pronunciation archive")
    parser.add_argument("--ffmpeg",type=Path,help="Local FFmpeg executable")
    args = parser.parse_args()
    if args.cache_only:
        align = None
        args.aligner = "cache only"
    elif args.aligner == "auto":
        from .fast_nus import ARCHIVE
        args.aligner = "archived" if ((args.archive or ARCHIVE)/"archive.json").is_file() else "indexed"
    if args.cache_only:
        pass
    elif args.aligner in ("indexed","archived"):
        from .fast_nus import align,INDEX,ARCHIVE
        if args.aligner == "archived":
            if not ((args.archive or ARCHIVE)/"archive.json").is_file():
                parser.error("Prepare the lossless pronunciation archive first; see local_sync/README.md.")
            align = partial(align,archive=args.archive or ARCHIVE)
        elif not (INDEX/"index.json").is_file():
            parser.error("Prepare the local pronunciation index first; see local_sync/README.md. Use --aligner legacy only for the older high-memory pipeline.")
        if args.runtime:
            if args.aligner != 'archived': parser.error('The standalone runtime requires the archived lexicon.')
            from .prepare_runtime import validate
            validate(args.runtime)
        align = partial(align,acoustic_outliers=args.acoustic_outliers,runtime=args.runtime,ffmpeg_path=args.ffmpeg)
    else:
        if args.runtime or args.archive or args.ffmpeg:
            parser.error('Standalone runtime options require the indexed or archived backend.')
        if args.acoustic_outliers:
            parser.error("Acoustic outlier support requires the indexed or archived backend.")
        from .legacy import align
    args.state.mkdir(parents=True,exist_ok=True)
    from .resources import process_lock
    # A second process, even on another port, cannot resume/write this state.
    # Recovery begins only after both state ownership and port binding succeed.
    with process_lock(args.state/'helper.lock'):
        token_path = args.state/"helper-key.txt"
        if not token_path.exists():
            token_path.write_text(secrets.token_urlsafe(32))
        token = token_path.read_text().strip()
        if len(token) < 32:
            raise ValueError("Invalid helper key file")
        manager = Manager(args.state,None if args.cache_only else partial(align,deadline=args.deadline),
                          capture_enabled=not args.cache_only)
        server = make_server(manager,token,args.port)
        try:
            recovery = manager.resume()
            print(f"Spotifixer local helper ({args.aligner}): http://127.0.0.1:{server.server_port}; key file: {token_path.resolve()}",flush=True)
            if recovery['resumed'] or recovery['rejected']:
                print(json.dumps({'recovery':recovery}),flush=True)
            server.serve_forever(poll_interval=.25)
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()


if __name__ == "__main__":
    main()
