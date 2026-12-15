import unittest

import torch

from acoustic import grid, W
from planning import actual_graph, assess, assignment, search
from sequences import audio_batch, commands, discretize, vote


class PlanningTests(unittest.TestCase):
    def test_signed_intervals(self):
        gaps = torch.tensor([-310, -290, 290, 310])
        self.assertEqual(discretize(gaps).tolist(), [-2, -1, 1, 2])

    def test_reserved_starts_and_axes(self):
        train, held, targets = grid(340)
        start, axis, signed, path = commands(340, held, targets)
        self.assertFalse(torch.isin(start, train[:, 0]).any())
        self.assertFalse(torch.isin(start, targets[train[:, 0], train[:, 1]]).any())
        self.assertTrue((axis.diff().abs() == 1).all())
        self.assertEqual(path.shape, (256, 4))
        self.assertTrue(torch.isin(signed, torch.tensor([-2, -1, 1, 2])).all())

    def test_reverse_and_assignment(self):
        axes = torch.arange(8) // 4
        steps = torch.tensor([-2, -1, 1, 2] * 2)
        raw = audio_batch(22, steps, False, False, 0.)
        torch.testing.assert_close(vote(raw.flip(1), True), -vote(raw, True))
        decoded = assignment(raw, axes)
        torch.testing.assert_close(decoded, steps)
        perm = torch.tensor([2, 0, 7, 5, 1, 4, 3, 6])
        torch.testing.assert_close(assignment(raw[perm], axes[perm]), decoded[perm])

    def test_wall_and_unit_command_cost(self):
        _, _, targets = grid(345)
        axes = torch.arange(8) // 4
        steps = torch.tensor([-2, -1, 1, 2] * 2)
        graph = actual_graph(targets, axes, steps)
        self.assertEqual(graph[0], [0, 0, 1, 2, 0, 0, W, 2 * W])
        self.assertEqual(len(search(graph, 0, 3 + 2 * W)), 3)
        self.assertEqual(search(graph, 0, 0), ())

    def test_wrong_prediction_cannot_use_real_graph(self):
        predicted = [[1, 0], [1, 1]]
        actual = [[0, 1], [1, 1]]
        result = assess(predicted, actual, [(0, 1)], [1])
        self.assertEqual(result["success"], 0)
        self.assertEqual(result["optimal"], 0)
        self.assertIsNone(search(predicted, 1, 0))
        self.assertEqual(assess(actual, actual, [(0, 1)], [1])["optimal"], 1)
