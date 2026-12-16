import json
import unittest
from compact_turn import run


class Measure(unittest.TestCase):
    def test_report(self):
        result = run()
        for k, v in result.pop('seeds').items():
            print('TURNDATA '+json.dumps([str(k), v], allow_nan=False))
        print('TURNDATA '+json.dumps(['meta', result]))
