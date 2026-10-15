from pathlib import Path
import tempfile
import unittest
from local_sync.resources import ffmpeg,process_lock


class LocalResources(unittest.TestCase):
    def test_missing_explicit_executable_does_not_silently_select_another(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError): ffmpeg(Path(directory)/'missing.exe')

    def test_a_second_job_cannot_take_ownership_and_exceptions_release_it(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'job.lock'
            with self.assertRaises(RuntimeError):
                with process_lock(path):
                    with self.assertRaises(OSError):
                        with process_lock(path): pass
                    raise RuntimeError('Simulated worker failure')
            with process_lock(path): pass


if __name__ == '__main__': unittest.main()
