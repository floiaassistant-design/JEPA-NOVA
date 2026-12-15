import unittest

from observation import World, assess, navigate


class ObservationTests(unittest.TestCase):
    def test_false_arrival_is_not_success(self):
        graph = [[1], [1]]
        counts = assess(graph, [[(1, 1)]], [[0], [1]], [[1], [0]], [(0, 1)],
                        [1], "immediate", (1,), 1)
        self.assertEqual(counts["success"], 0)
        self.assertEqual(counts["false_stop"], 1)
        self.assertEqual(counts["failed_commands"], 1)

    def test_repeated_error_and_no_lookahead(self):
        worlds = [World([[0], [1]], [[1], [0]], 0, "repeated", 12) for _ in range(2)]
        for _ in range(12):
            first = worlds[0].step(0)
            self.assertEqual(first, worlds[1].step(0))
            self.assertEqual(first, worlds[0].reread())
            worlds[0].reread()
            self.assertEqual(worlds[0].position, 0)
        self.assertEqual(worlds[0].checks, 24)
        self.assertEqual(worlds[1].checks, 0)

    def test_rollback_restores_previous_column(self):
        graph = [[2], [2], [2]]
        reports = iter([1, 0, 2])
        end, updated, revoked = navigate(graph, [[(2, 2, 2), (1, 2, 2)]],
                                         lambda b: next(reports), 0, 2, "rollback")
        self.assertEqual((end, revoked), (2, 1))
        self.assertEqual(updated, graph)

    def test_confirmation_does_not_transfer_first_observation(self):
        graph = [[2], [1], [2]]
        args = (graph, [[(2, 1, 2), (1, 2, 2)]], lambda b: 1, 0, 2)
        self.assertEqual(navigate(*args, "confirm")[1][1], [1])
        self.assertEqual(graph[0], [2])

    def test_select_checks_goal_only_on_expected_path(self):
        graph = [[1], [2], [2]]
        steps = iter([1, 2])
        checks = iter([2, 2])
        end, _, _ = navigate(graph, [[(1, 2, 2)]], lambda b: next(steps),
                             0, 2, "select", lambda: next(checks))
        self.assertEqual(end, 2)
        self.assertEqual(list(checks), [])

    def test_spacing_does_not_change_physical_position(self):
        world = World([[1], [1]], [[1], [0]], 0, 0.65, 20)
        world.step(0)
        world.reread(3)
        world.reread(3)
        self.assertEqual((world.position, world.used, world.checks, world.wait), (1, 1, 2, 6))

    def test_early_stop_preserves_majority(self):
        for seed in range(32):
            results = []
            for policy in ("spaced", "early"):
                graph = [[1], [1]]
                world = World(graph, [[1], [0]], 0, 0.65, seed)
                results.append(navigate(graph, [[(1, 1)]], world.step, 0, 1, policy, world.reread))
            self.assertEqual(results[0], results[1])
