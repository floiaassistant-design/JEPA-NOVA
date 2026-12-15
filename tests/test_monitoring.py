import unittest

import torch

from monitoring import BLOCK, PAIRS, evaluate, monitor, reference_errors, select, trial


class MonitoringTests(unittest.TestCase):
    def test_isolated_failures(self):
        for i in range(3):
            block = torch.zeros(BLOCK // 2, 3, dtype=torch.long)
            block[:, i] = 1
            base = torch.zeros(3)
            for policy in ("rotate", "half"):
                self.assertEqual(monitor(block, base, policy), i)
                self.assertFalse((select(i, 384) == i).any())
            self.assertEqual(monitor(block, base, "fixed"), 3 if i < 2 else -1)

    def test_budget_and_unobserved_sources(self):
        block = torch.zeros(BLOCK // 2, 3, dtype=torch.long)
        idx = torch.arange(BLOCK // 4)
        block[idx, 2 - idx % 3] = 1
        block[BLOCK // 4:] = 2
        self.assertEqual(monitor(block, torch.zeros(3), "half"), -1)
        self.assertTrue((block[idx[:, None], PAIRS[idx % 3]] == 0).all())

    def test_common_error_and_reference(self):
        answers = torch.ones(BLOCK, 3, dtype=torch.long)
        truth = torch.zeros(BLOCK, dtype=torch.long)
        result = evaluate(answers, truth, torch.zeros(3), None)
        for policy in result["policies"].values():
            self.assertEqual(policy["flags"], [-1])
            self.assertEqual(policy["accuracy"], [0.])
        self.assertEqual(reference_errors(answers, truth), [24])
        truth[24:] = 1
        self.assertEqual(reference_errors(answers, truth), [24])

    def test_no_future_feedback(self):
        answers = torch.zeros(BLOCK, 3, dtype=torch.long)
        truth = torch.zeros(BLOCK, dtype=torch.long)
        answers[BLOCK // 2:, 0] = 1
        result = evaluate(answers, truth, torch.zeros(3), 0)
        self.assertEqual(result["policies"]["rotate"]["flags"], [-1])

    def test_smoke(self):
        r = trial(245, steps=2, reference=True)
        self.assertEqual(len(r["cases"]), 8)
        self.assertEqual(len(r["cases"]["stable"]["reference_errors"]), 8)
