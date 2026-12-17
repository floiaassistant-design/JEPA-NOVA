import subprocess
import sys
import unittest


class Measure(unittest.TestCase):
    def test_real(self):
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--only-binary=:all:', 'av==16.1.0'], check=True)
        subprocess.run([sys.executable, '-c', "from control_distance import run; import json; r=run(); print('NOVADATA '+json.dumps(['meta', {k:v for k,v in r.items() if k!='films'}])); [print('NOVADATA '+json.dumps([k,v],allow_nan=False)) for k,v in r['films'].items()]"], check=True)
