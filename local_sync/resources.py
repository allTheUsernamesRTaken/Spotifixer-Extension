"""Local executable lookup and crash-released job ownership, no ML imports."""
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
from .core import ROOT


def ffmpeg(explicit=None):
    if explicit:
        if Path(explicit).is_file(): return str(Path(explicit).resolve())
        raise ValueError('Configured FFmpeg executable does not exist')
    candidates = [shutil.which('ffmpeg'),
        ROOT/'experiments/lyrics-alignment/.tools/ffmpeg'/('ffmpeg.exe' if os.name=='nt' else 'ffmpeg')]
    for value in candidates:
        if value and Path(value).is_file(): return str(Path(value).resolve())
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as error:
        raise ValueError('Provide a local FFmpeg executable with --ffmpeg') from error


@contextmanager
def process_lock(path):
    """Use the same crash-released lock as research jobs sharing the aligner."""
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as handle:
        handle.seek(0,os.SEEK_END)
        if handle.tell()==0: handle.write(b'0'); handle.flush()
        handle.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try: yield
        finally:
            handle.seek(0)
            if os.name=='nt': msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
            else: fcntl.flock(handle,fcntl.LOCK_UN)
