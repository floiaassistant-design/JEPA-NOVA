import json
import unittest
from pixel_memory import run


class Measure(unittest.TestCase):
    def test_report(self):
        report = run(True)
        for key, val in report.items():
            print('E10DATA '+json.dumps([key, val], allow_nan=False))
