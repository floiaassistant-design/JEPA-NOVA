import random
import unittest

from acoustic import grid
from budget import Clock
from obstacles import barriers, close_links, graph_for, infer_block, layout, navigate
from planning import search


class ObstacleTests(unittest.TestCase):
    def setUp(self):
        _, self.held, targets = grid(400)
        self.neighbors = targets.tolist()

    def test_command_drift_before_report(self):
        for motion in (0., 1.):
            clock = Clock([[1], [1]], [[1], [0]], 0, 1, 0., 2, motion)
            clock.step(0)
            self.assertEqual(clock.position, 1 - int(motion))
            self.assertEqual(clock.left, 0)

    def test_no_jumping(self):
        self.assertEqual(graph_for(self.neighbors, {1})[0][4], 0)
        self.assertEqual(graph_for(self.neighbors, {2})[0][4], 1)
        self.assertEqual(infer_block(self.neighbors, 0, 4, 1), 2)
        self.assertIsNone(infer_block(self.neighbors, 0, 5, 0))

    def test_barrier_blocks_both_directions_only(self):
        changed = close_links(self.neighbors, {(0, 1)})
        self.assertEqual(changed[0][0], 0)
        self.assertEqual(changed[1][1], 1)
        self.assertEqual(changed[2][1], 1)
        self.assertEqual(self.neighbors[0][0], 1)

    def test_connected_and_reserved(self):
        rng = random.Random(2)
        walls = layout(self.neighbors, self.held.tolist(), rng)
        self.assertEqual(len(walls), 10)
        self.assertTrue(walls.isdisjoint(self.held.tolist()))
        graph = close_links(self.neighbors, barriers(self.neighbors, rng))
        self.assertTrue(all(search(graph, 0, i) is not None for i in range(len(graph))))

    def test_unseen_link_and_memory_reset(self):
        initial = graph_for(self.neighbors, set())
        real = graph_for(close_links(self.neighbors, {(0, 1)}), set())
        success, _, found = navigate(self.neighbors, initial, lambda i, a: real[i][a],
                                     0, 1, "link")
        self.assertTrue(success)
        self.assertEqual(found, {(0, 1)})
        self.assertEqual(initial[0][0], 1)
