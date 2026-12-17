import subprocess
import sys
import unittest


class Measure(unittest.TestCase):
    def test_real(self):
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--only-binary=:all:', 'av==16.1.0'], check=True)
        subprocess.run([sys.executable, '-c', "from archive_horizons import run; import json; r=run(); rows=r.pop('results'); print('NOVADATA '+json.dumps(['meta', r])); [print('NOVADATA '+json.dumps([k,v],allow_nan=False)) for k,v in rows.items()]"], check=True)
