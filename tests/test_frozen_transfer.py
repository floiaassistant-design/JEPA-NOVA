import unittest
from frozen_transfer import check_sources, CONFIGS
from transfer_samples import parse_annotations, select_ids


class FrozenTransferTests(unittest.TestCase):
    def test_hash_duplicate(self):
        with self.assertRaises(ValueError):
            check_sources({"new": "abc"}, {"old": "abc"})

    def test_id_duplicate(self):
        with self.assertRaises(ValueError):
            check_sources({"old": "different"}, {"old": "abc"})

    def test_duplicates_inside_test(self):
        with self.assertRaises(ValueError):
            check_sources({"a": "x", "b": "x"}, {})

    def test_distinct(self):
        check_sources({"new": "xyz"}, {"old": "abc"})

    def test_frozen(self):
        self.assertEqual(CONFIGS["fusion_bounded"], ("fusion", .2, .05))
        self.assertEqual(CONFIGS["profile_bounded"], ("profile", .2, .05))

    def test_selection(self):
        a, b = "2015-03-20-02-51-49", "2015-03-20-02-51-50-123"
        html = a + "_denoised_thumb.mp4 " + b + "_denoised_thumb.mp4"
        self.assertEqual(select_ids(html, [a, b], [a]), [b])
        self.assertEqual(select_ids(html, [a], [a]), [])

    def test_parse(self):
        self.assertEqual(parse_annotations("2.1 wood hit None\n2.8 wood scratch\n3.2 None\n"),
                         {"hit": [2.1], "scratch": [2.8], "None": [3.2]})

    def test_reject_untyped(self):
        with self.assertRaises(ValueError):
            parse_annotations("3.1\n")

    def test_reject_ambiguous(self):
        with self.assertRaises(ValueError):
            parse_annotations("2.1 hit scratch\n")
