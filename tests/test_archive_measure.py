import json
import unittest
from hits_archive import run


class Measure(unittest.TestCase):
    def test_real(self):
        print('NOVADATA '+json.dumps(run(), allow_nan=False))
