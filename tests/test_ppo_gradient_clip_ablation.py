import unittest

from scripts.run_ppo_gradient_clip_ablation import (
    CONDITIONS,
    LINEAGE_SEEDS,
    _wilson_interval,
)


class PPOGradientClipAblationTests(unittest.TestCase):
    def test_design_changes_only_declared_factor(self) -> None:
        baseline = CONDITIONS[0]
        self.assertEqual(len(LINEAGE_SEEDS), 3)
        self.assertEqual(len(CONDITIONS), 4)
        for condition in CONDITIONS[1:3]:
            self.assertEqual(condition["learning_rate"], baseline["learning_rate"])
            self.assertNotEqual(condition["max_grad_norm"], baseline["max_grad_norm"])
            self.assertEqual(condition["changed_factor"], "max_grad_norm")
        learning_rate = CONDITIONS[3]
        self.assertEqual(
            learning_rate["max_grad_norm"], baseline["max_grad_norm"]
        )
        self.assertNotEqual(
            learning_rate["learning_rate"], baseline["learning_rate"]
        )
        self.assertEqual(learning_rate["changed_factor"], "learning_rate")

    def test_wilson_interval_contains_observed_rate(self) -> None:
        low, high = _wilson_interval(50, 100)
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)
        self.assertEqual(_wilson_interval(0, 0), [0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
