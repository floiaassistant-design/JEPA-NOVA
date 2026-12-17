import subprocess
import sys
import unittest


class Measure(unittest.TestCase):
    def test_real(self):
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--only-binary=:all:', 'av==16.1.0'], check=True)
        subprocess.run([sys.executable, '-c', "from symmetric_encoder import run; import json; print('NOVADATA '+json.dumps(run(), allow_nan=False))"], check=True)
