from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.train_ppo_gpu_group import _load_job_spec, run_group


class _FakeSearchService:
    instances: list["_FakeSearchService"] = []

    def __init__(self, **kwargs) -> None:
        self.config = kwargs
        self.closed = False
        self._metrics = {
            "submitted_decisions": 4.0,
            "maximum_models_per_batch": 2.0,
        }
        type(self).instances.append(self)

    @property
    def metrics(self):
        return dict(self._metrics)

    def close(self, *, timeout_seconds: float) -> None:
        self.timeout_seconds = timeout_seconds
        self.closed = True


class GroupedPPOTrainingTests(unittest.TestCase):
    def setUp(self) -> None:
        _FakeSearchService.instances.clear()

    def _spec(self, directory: Path) -> dict[str, object]:
        return {
            "schema_version": 1,
            "gpu": 0,
            "metrics_output": str(directory / "group.json"),
            "search_service": {
                "process_workers": 4,
                "start_method": "spawn",
                "batch_wait_seconds": 0.002,
                "max_batch_size": 12,
            },
            "jobs": [
                {
                    "seed": seed,
                    "argv": ["--master-seed", str(seed)],
                    "stdout": str(directory / f"seed_{seed}.log"),
                    "stderr": str(directory / f"seed_{seed}.stderr.log"),
                }
                for seed in (101, 102)
            ],
        }

    def test_job_spec_validation_rejects_duplicate_seed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "spec.json"
            payload = self._spec(Path(temp_dir))
            payload["jobs"][1]["seed"] = 101
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                _load_job_spec(path)

    def test_group_shares_one_service_and_writes_aggregate_metrics(self) -> None:
        seen_services = []

        def fake_train(argv, **kwargs):
            seen_services.append(kwargs["shared_search_service"])
            seed = int(argv[-1])
            return {
                "completed_agent_steps": seed * 10,
                "agent_steps_per_second": float(seed),
            }

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            spec = self._spec(root)
            with (
                patch(
                    "scripts.train_ppo_gpu_group."
                    "GlobalPPOKnownDeckMCTSService",
                    _FakeSearchService,
                ),
                patch(
                    "scripts.train_ppo_gpu_group.train_ppo.main",
                    side_effect=fake_train,
                ),
            ):
                report = run_group(spec)

            saved = json.loads(
                (root / "group.json").read_text(encoding="utf-8")
            )

        self.assertEqual(report["state"], "completed")
        self.assertEqual(saved["state"], "completed")
        self.assertEqual(len({id(service) for service in seen_services}), 1)
        self.assertIs(seen_services[0], _FakeSearchService.instances[0])
        self.assertTrue(_FakeSearchService.instances[0].closed)
        self.assertEqual(
            report["search_service_metrics"][
                "maximum_models_per_batch"
            ],
            2.0,
        )

    def test_one_job_failure_cancels_group_and_preserves_report(self) -> None:
        def fake_train(argv, **kwargs):
            if argv[-1] == "101":
                raise RuntimeError("expected failure")
            return {
                "completed_agent_steps": 1020,
                "agent_steps_per_second": 102.0,
            }

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            spec = self._spec(root)
            with (
                patch(
                    "scripts.train_ppo_gpu_group."
                    "GlobalPPOKnownDeckMCTSService",
                    _FakeSearchService,
                ),
                patch(
                    "scripts.train_ppo_gpu_group.train_ppo.main",
                    side_effect=fake_train,
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "grouped PPO"):
                    run_group(spec)
            saved = json.loads(
                (root / "group.json").read_text(encoding="utf-8")
            )

        self.assertEqual(saved["state"], "failed")
        self.assertEqual(saved["jobs"]["101"]["state"], "failed")
        self.assertTrue(_FakeSearchService.instances[0].closed)


if __name__ == "__main__":
    unittest.main()
