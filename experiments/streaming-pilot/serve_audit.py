"""Loopback-only static audit server with real byte ranges for audio seeking."""
import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from functools import partial
import os
from pathlib import Path
import re


class RangeHandler(SimpleHTTPRequestHandler):
    def send_head(self):
        self.byte_range=None
        path=Path(self.translate_path(self.path))
        if not path.is_file():
            return super().send_head()
        try:
            source=path.open('rb')
        except OSError:
            self.send_error(404);return None
        stat=os.fstat(source.fileno());length=stat.st_size
        start,end=0,length-1
        requested=self.headers.get('Range')
        if requested:
            match=re.fullmatch(r'bytes=(\d*)-(\d*)',requested.strip())
            if not match or not any(match.groups()):
                source.close();self.send_error(416);return None
            first,last=match.groups()
            if first:
                start=int(first);end=min(int(last),length-1) if last else length-1
            else:
                start=max(0,length-int(last))
            if not 0<=start<=end<length:
                source.close();self.send_response(416)
                self.send_header('Content-Range',f'bytes */{length}')
                self.send_header('Content-Length','0');self.end_headers();return None
            self.byte_range=(start,end)
        self.send_response(206 if requested else 200)
        self.send_header('Content-Type',self.guess_type(str(path)))
        self.send_header('Content-Length',str(end-start+1))
        self.send_header('Accept-Ranges','bytes')
        self.send_header('Cache-Control','no-store')
        if requested:
            self.send_header('Content-Range',f'bytes {start}-{end}/{length}')
        self.end_headers();source.seek(start)
        return source

    def copyfile(self,source,outputfile):
        if self.byte_range is None:
            return super().copyfile(source,outputfile)
        remaining=self.byte_range[1]-self.byte_range[0]+1
        try:
            while remaining:
                data=source.read(min(128*1024,remaining))
                if not data: break
                outputfile.write(data);remaining-=len(data)
        except (BrokenPipeError,ConnectionResetError):
            pass  # Browser discarded an old excerpt/range.


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,required=True)
    parser.add_argument('--port',type=int,default=8794)
    args=parser.parse_args()
    directory=args.directory.resolve()
    if not directory.is_dir(): parser.error('Missing audit directory')
    with ThreadingHTTPServer(('127.0.0.1',args.port),partial(RangeHandler,directory=str(directory))) as server:
        print(f'Listening audit: http://127.0.0.1:{args.port}/quick.html',flush=True)
        try: server.serve_forever()
        except KeyboardInterrupt: pass
