import json
import unittest
from frequency_noise import run


class Measure(unittest.TestCase):
    def test_report(self):
        result = run()
        for k, v in result.pop('seeds').items():
            print('NOVADATA '+json.dumps([str(k), v], allow_nan=False))
        print('NOVADATA '+json.dumps(['meta', result]))
