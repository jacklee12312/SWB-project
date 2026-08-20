import unittest

from scripts.run_ppo_frozen_gauntlet import (
    adjusted_pair_score,
    build_jobs,
    _iqm_proxy,
    _wilson_interval,
)


class PPOFrozenGauntletTests(unittest.TestCase):
    def _models(self):
        return [
            {
                "model_id": f"g{generation}_seed_{seed}",
                "generation": generation,
                "lineage_seed": seed,
                "checkpoint_path": f"g{generation}_{seed}.pt",
            }
            for generation in range(3)
            for seed in range(6)
        ]

    def test_job_plan_has_full_directed_matrix_and_random_lower_bound(self):
        jobs = build_jobs(self._models())
        self.assertEqual(len(jobs), 342)
        self.assertEqual(len({job["job_id"] for job in jobs}), 342)
        self.assertTrue(all(
            job["opponent_id"] == "random_legal" for job in jobs[:18]
        ))
        checkpoint_jobs = [
            job for job in jobs if job["opponent_id"] != "random_legal"
        ]
        self.assertEqual(len(checkpoint_jobs), 18 * 18)

    def test_adjusted_pair_score_is_reciprocal(self):
        forward = adjusted_pair_score(0.7, 0.4)
        reverse = adjusted_pair_score(0.4, 0.7)
        self.assertAlmostEqual(forward, 0.65)
        self.assertAlmostEqual(forward + reverse, 1.0)
        self.assertEqual(adjusted_pair_score(0.6, None), 0.6)
        self.assertEqual(adjusted_pair_score(None, 0.4), 0.6)

    def test_compact_statistics(self):
        self.assertEqual(_iqm_proxy([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]), 0.35)
        low, high = _wilson_interval(50, 100)
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)


if __name__ == "__main__":
    unittest.main()
