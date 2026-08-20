import json
import tempfile
import unittest
from pathlib import Path

from scripts.run_ppo_diagnostic_probe import (
    METRIC_NAMES,
    build_shared_opponent_manifest,
    classify_probe,
    has_consecutive_threshold,
    metric_summary,
    parse_update_rows,
)


class PPODiagnosticProbeTests(unittest.TestCase):
    def _population(self):
        entries = []
        for role, count in (
            ("active_latest", 6),
            ("historical_archive", 24),
            ("evaluation_anchor", 3),
        ):
            for index in range(count):
                entries.append({
                    "opponent_id": f"{role}_{index}",
                    "role": role,
                    "sampling_weight": 0.0,
                    "training_eligible": False,
                })
        return {"contract": {"test": True}, "entries": entries}

    def test_shared_manifest_uses_common_seventy_thirty_pool(self):
        manifest = build_shared_opponent_manifest(self._population())
        active = [
            row for row in manifest["entries"] if row["role"] == "active_latest"
        ]
        archive = [
            row
            for row in manifest["entries"]
            if row["role"] == "historical_archive"
        ]
        anchors = [
            row
            for row in manifest["entries"]
            if row["role"] == "evaluation_anchor"
        ]
        self.assertAlmostEqual(sum(row["sampling_weight"] for row in active), 0.7)
        self.assertAlmostEqual(sum(row["sampling_weight"] for row in archive), 0.3)
        self.assertTrue(all(row["training_eligible"] for row in active + archive))
        self.assertTrue(all(not row["training_eligible"] for row in anchors))
        self.assertTrue(all(row["sampling_weight"] == 0.0 for row in anchors))

    def test_parse_update_rows_ignores_non_update_json(self):
        row = {name: 0.1 for name in METRIC_NAMES}
        row.update({"agent_steps": 2048, "completed_episodes": 10, "updates": 1})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training.log"
            path.write_text(
                json.dumps(row) + "\n" + json.dumps({"periodic_checkpoint": "x"}) + "\n",
                encoding="utf-8",
            )
            parsed = parse_update_rows(path)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["agent_steps"], 2048.0)

    def test_metric_helpers_and_classification(self):
        self.assertTrue(has_consecutive_threshold([0.0, 0.4, 0.5, 0.6], 0.3, 3))
        self.assertFalse(has_consecutive_threshold([0.4, 0.0, 0.4], 0.3, 2))
        summary = metric_summary([1.0, 2.0, 3.0, 4.0])
        self.assertEqual(summary["first_half_mean"], 1.5)
        self.assertEqual(summary["second_half_mean"], 3.5)
        singleton = metric_summary([2.0])
        self.assertEqual(singleton["first_half_mean"], 2.0)
        self.assertEqual(singleton["second_half_mean"], 2.0)
        lineages = []
        for seed in range(6):
            lineages.append({
                "lineage_seed": seed,
                "safety_passed": True,
                "metric_series": {
                    "explained_variance": {"second_half_mean": -0.1 if seed < 4 else 0.1}
                },
                "persistent_update_alerts": {"approx_kl": False},
            })
        diagnosis = classify_probe(lineages)
        self.assertEqual(diagnosis["conclusion"], "critic_unhealthy_do_not_scale")
        self.assertFalse(diagnosis["scale_allowed_by_stage_1"])

    def test_gradient_clipping_alone_requests_review_not_ppo_failure(self):
        lineages = [
            {
                "lineage_seed": seed,
                "safety_passed": True,
                "metric_series": {
                    "explained_variance": {"second_half_mean": 0.4}
                },
                "persistent_update_alerts": {
                    "approx_kl": False,
                    "clip_fraction": False,
                    "grad_clip_fraction": True,
                },
            }
            for seed in range(6)
        ]
        diagnosis = classify_probe(lineages)
        self.assertEqual(
            diagnosis["conclusion"],
            "gradient_clipping_high_requires_minimal_ablation",
        )
        self.assertEqual(
            diagnosis["persistent_policy_update_alert_lineages"], []
        )
        self.assertEqual(
            diagnosis["persistent_gradient_clip_alert_lineages"],
            list(range(6)),
        )


if __name__ == "__main__":
    unittest.main()
