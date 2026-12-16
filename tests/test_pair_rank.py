import unittest

from pair_rank import scenes, evaluate, fit, credit, contrast, dot, sub


class PairTests(unittest.TestCase):
    def test_distance_and_order(self):
        h = [(0, 0), (1, 0), (2, 1)]
        options = [(4, 3), (2, 2)]
        self.assertEqual(dot(contrast(h, options), [-1, 0, 4]), 5)
        self.assertEqual(credit(0), .5)
        models, _ = fit(scenes(128, 10))
        batch = list(scenes(64, 11))
        reverse = [(h, o[::-1], 1-y) if scene else None
                   for scene in batch for h, o, y in [scene or (None, None, None)]]
        self.assertEqual(evaluate(batch, models), evaluate(reverse, models))

    def test_shift_and_shock(self):
        a, b, c = [list(scenes(64, 12, shock, shift))
                   for shock, shift in [(False, 0), (False, 3), (True, 0)]]
        common = 0
        for x, y, z in zip(a, b, c):
            if x and y and z:
                common += 1
                self.assertEqual(x[0], z[0])
                self.assertEqual(x[2], y[2])
                self.assertEqual(x[0][0], y[0][0])
                self.assertEqual(sub(y[1][1-x[2]], x[1][1-x[2]]), (3, 0))
        self.assertGreater(common, 40)

    def test_fusion(self):
        row = evaluate([None], {'v': [-1, 0, 4]})
        self.assertEqual(row['fused'], 1)
        self.assertEqual(row['scores']['v']['total'], 0)
