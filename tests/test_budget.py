import unittest

from budget import Clock, navigate


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.graph = [[1], [1]]
        self.options = [[(1, 1)]]
        self.adjacent = [[1], [0]]

    def clock(self, budget, drift=0):
        return Clock(self.graph, self.adjacent, 0, budget, drift, 2)

    def test_shared_budget(self):
        clock = self.clock(4)
        clock.step(0)
        clock.check(3)
        self.assertEqual((clock.moves, clock.wait, clock.left), (1, 3, 0))
        with self.assertRaises(ValueError):
            clock.step(0)
        with self.assertRaises(ValueError):
            clock.check(1)

    def test_drift_only_while_waiting(self):
        clock = self.clock(7, 1)
        clock.step(0)
        self.assertEqual(clock.position, 1)
        clock.check(3)
        self.assertEqual((clock.position, clock.shifts), (0, 3))
        clock.check(3)
        self.assertEqual(clock.position, 1)

    def test_no_wait_on_expected_arrival(self):
        for policy in ("fresh", "late"):
            clock = self.clock(12)
            self.assertEqual(navigate(self.graph, self.options, 0, 1, clock, policy), 1)
            self.assertEqual(clock.wait, 0)

    def test_surprise_recheck_disagreement(self):
        clock = Clock([[1], [1], [2]], [[1], [0], [1]], 0, 2, 1, 2)
        node = navigate([[2], [1], [1]], [[(2, 1, 1)]], 0, 1, clock, "fresh")
        self.assertEqual((clock.wait, clock.left), (1, 0))
        self.assertEqual(node, 0)

    def test_all_policies_respect_limit(self):
        for policy in ("immediate", "arrival", "surprise", "fresh", "late", "once"):
            for budget in range(1, 14):
                clock = self.clock(budget, 0.1)
                navigate(self.graph, self.options, 0, 1, clock, policy)
                self.assertEqual(clock.moves + clock.wait + clock.left, budget)
                self.assertGreaterEqual(clock.left, 0)
