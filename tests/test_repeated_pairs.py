import unittest

from grouped_pairs import compare, grouped
from repeated_pairs import pool, readings, scores


class RepeatTests(unittest.TestCase):
    def test_scales(self):
        opts = [[(0.,)*3]*2+[(2.,)*3]*2]*2
        self.assertAlmostEqual(pool(opts)[1], 4/3)
        self.assertEqual(grouped(opts)[1], 4.)
        self.assertEqual(pool(opts)[0], grouped(opts)[0])

    def test_shared_bias(self):
        for split in (False, True):
            seen = 0
            for _, _, opts, _ in readings(32, 7, 'clean', .3, 1., split):
                if opts:
                    seen += 1
                    self.assertEqual(opts[0][0], opts[0][1])
                    self.assertEqual(opts[0][0] != opts[0][2], split)
            self.assertGreater(seen, 10)

    def test_past_and_order(self):
        clean = readings(64, 13, 'clean')
        stress = readings(64, 13, 'target', .3, .75, True)
        for a, b in zip(clean, stress, strict=True):
            self.assertEqual(a[1], b[1])
            self.assertEqual(a[2] is None, b[2] is None)
            (h, o, _), past, opts, swap = b
            for build in (scores, compare):
                direct = build(h, o, past, opts, swap)
                rev = build(h, o[::-1], past, opts and opts[::-1], swap)
                for k, matrix in direct.items():
                    for row, other in zip(matrix, rev[k]):
                        for x, y in zip(row, other[::-1]):
                            self.assertAlmostEqual(x, y)
                    if opts is None:
                        self.assertEqual(matrix, direct['motion'])
