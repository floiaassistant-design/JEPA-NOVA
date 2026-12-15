import unittest

from feedback import exploratory_button, navigate


class FeedbackTests(unittest.TestCase):
    def test_limit_and_local_memory(self):
        graph = [[1, 1], [1, 1]]
        options = [[(1, 1), (0, 0)], [(1, 1)]]
        def observe(node, button):
            return button

        self.assertEqual(navigate(graph, options, observe, 0, 1, "replan", 3)[:2], ("limit", 3))
        self.assertEqual(navigate(graph, options, observe, 0, 1, "local")[:2], ("success", 2))
        self.assertEqual(graph[0], [1, 1])

    def test_only_unique_effect_transfers(self):
        graph = [[2], [1], [2]]
        actual = (1, 2, 2)
        def observe(node, button):
            return actual[node]

        choices = [[(2, 1, 2), actual]]
        self.assertEqual(navigate(graph, choices, observe, 0, 2, "transfer"),
                         ("success", 2, 1, 1, 0))
        choices[0].append((1, 1, 1))
        self.assertEqual(navigate(graph, choices, observe, 0, 2, "transfer"),
                         ("absent", 1, 1, 0, 0))

    def test_probe_only_after_dead_end(self):
        graph = [[0], [1]]
        options = [[(0, 1), (1, 1)]]
        calls = []
        def observe(node, button):
            calls.append((node, button))
            return 1

        self.assertEqual(navigate(graph, options, observe, 0, 1, "transfer")[0], "absent")
        self.assertEqual(calls, [])
        self.assertEqual(navigate(graph, options, observe, 0, 1, "explore", 1),
                         ("success", 1, 1, 1, 1))
        self.assertEqual(calls, [(0, 0)])
        self.assertIsNone(exploratory_button(graph, options, {(0, 0): 0}, 0, 1))

    def test_start_is_goal(self):
        self.assertEqual(navigate([[0]], [[(0,)]], None, 0, 0, "explore"),
                         ("success", 0, 0, 0, 0))
