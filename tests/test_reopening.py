import random
import unittest

from acoustic import grid
from obstacles import close_links, graph_for
from reopening import mixed, refresh, traversable


class ReopeningTests(unittest.TestCase):
    def test_wall_is_not_a_source_of_open_links(self):
        neighbors = grid(405)[2].tolist()
        for wall in (0, 1):
            graph = graph_for(neighbors, {wall})
            self.assertFalse(traversable(graph, (0, 1)))
            self.assertFalse(traversable(graph, (1, 0)))

    def test_local_checks_only_remembered_adjacent_links(self):
        memory = {(0, 1): 0, (1, 2): 0, (0, 10): 1}
        checks = refresh(memory, 0, 2, "local", lambda link: link != (0, 10))
        self.assertEqual(checks, 2)
        self.assertEqual(memory, {(1, 2): 0, (0, 10): 1})

    def test_expiry(self):
        memory = {(1, 2): 1}
        refresh(memory, 0, 3, "expire", None)
        self.assertTrue(memory)
        refresh(memory, 0, 4, "expire", None)
        self.assertFalse(memory)

    def test_mixed_map(self):
        _, held, targets = grid(405)
        neighbors = targets.tolist()
        walls, fixed, temp = mixed(neighbors, held.tolist(), random.Random(1))
        self.assertEqual((len(walls), len(fixed), len(temp)), (5, 6, 12))
        self.assertTrue(walls.isdisjoint(held.tolist()))
        before = graph_for(close_links(neighbors, fixed | temp), walls)
        after = graph_for(close_links(neighbors, fixed), walls)
        for link in temp:
            self.assertFalse(traversable(before, link))
            self.assertTrue(traversable(after, link))
        for link in fixed:
            self.assertFalse(traversable(after, link))

    def test_second_check_only_on_positive_report(self):
        for answers, checks, cleared in [([False], 1, False), ([True, False], 2, False),
                                         ([True, True], 2, True)]:
            responses = iter(answers)
            memory = {(0, 1): 0}
            count = refresh(memory, 0, 1, "double", lambda _: next(responses))
            self.assertEqual(count, checks)
            self.assertEqual(not memory, cleared)
