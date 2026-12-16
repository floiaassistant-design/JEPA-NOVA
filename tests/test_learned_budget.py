import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from learned_samples import fetch_media


class BudgetTests(unittest.TestCase):
    def test_uneven_sizes(self):
        with tempfile.TemporaryDirectory() as d, patch("learned_samples.LIMIT", 5), \
                patch("learned_samples.download", side_effect=[b"x"*7, b"y"*3]) as get:
            fetch_media(Path(d), ["a.mp4", "b.mp4"])
            self.assertEqual([x.kwargs["limit"] for x in get.call_args_list], [10, 3])
            self.assertEqual((Path(d)/"b.mp4").read_bytes(), b"yyy")
