import json
import unittest
from ranked_memory import run


class Measure(unittest.TestCase):
    def test_report(self):
        result = run()
        for k, v in result.pop('seeds').items():
            print('E10DATA '+json.dumps([str(k), v], allow_nan=False))
        print('E10DATA '+json.dumps(['meta', result]))
