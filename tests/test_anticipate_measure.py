import json
import unittest
from video_preflight import run


class Measure(unittest.TestCase):
    def test_real(self):
        import subprocess
        import sys
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--only-binary=:all:', 'av==16.1.0'], check=True)
        print('NOVADATA '+json.dumps(run(), allow_nan=False))
