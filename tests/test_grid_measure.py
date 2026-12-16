import json
import unittest
from grid_precision import run


class Measure(unittest.TestCase):
    def test_report(self):
        result = run()
        for k, v in result.pop('seeds').items():
            print('GRIDDATA '+json.dumps([str(k), v], allow_nan=False))
        print('GRIDDATA '+json.dumps(['meta', result]))
