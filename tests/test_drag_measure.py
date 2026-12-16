import json
import unittest
from drag_memory import run


class Measure(unittest.TestCase):
    def test_report(self):
        result = run()
        for k, v in result.pop('seeds').items():
            print('DRAGDATA '+json.dumps([str(k), v], allow_nan=False))
        print('DRAGDATA '+json.dumps(['meta', result]))
