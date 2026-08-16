from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from types import SimpleNamespace

from swb.integration.vision import VisionSnapshotStore, validate_card_snapshot
from swb.simulator.server import build_server


def _card(
    track_id: str,
    *,
    status: str = "matched",
    temporal_status: str = "committed",
    card_id: str = "10001110",
) -> dict[str, object]:
    candidates = [
        {
            "canonical_card_id": card_id,
            "asset_id": f"{card_id}:base:hash",
            "variant": "base",
            "score": 0.91,
        }
    ]
    return {
        "track_id": track_id,
        "bbox_xywh": [20.0, 30.0, 80.0, 110.0],
        "bbox_normalized": [0.03125, 0.0625, 0.125, 0.229167],
        "status": status,
        "temporal_status": temporal_status,
        "canonical_card_id": card_id if status == "matched" else None,
        "name_zh_cn": "测试卡牌" if status == "matched" else None,
        "asset_id": f"{card_id}:base:hash" if status == "matched" else None,
        "variant": "base" if status == "matched" else None,
        "detector_confidence": 0.94,
        "top1_score": 0.91,
        "top1_top2_margin": 0.16,
        "candidates": candidates,
    }


def _snapshot(cards: list[dict[str, object]]) -> dict[str, object]:
    return {
        "schema_version": 1,
        "snapshot_kind": "swb-vision-card-snapshot",
        "snapshot_id": "desktop-session:00000002",
        "captured_at_unix_seconds": 1786780800.5,
        "status": "confirmed",
        "committed": True,
        "catalog_version": "catalog-test",
        "producer": {
            "name": "swb-vision",
            "models": {
                "detector": "detector-v3",
                "resolver": "resolver-v6",
                "gate": "gate-v4",
            },
        },
        "capture": {
            "frame_index": 2,
            "region_xywh": [0, 0, 640, 480],
            "image_size": [640, 480],
        },
        "capabilities": {
            "card_identity": True,
            "temporal_consensus": True,
            "scene": False,
            "side": False,
            "zone": False,
            "runtime_stats": False,
            "resources": False,
            "legal_actions": False,
        },
        "cards": cards,
    }


class VisionSnapshotStoreTests(unittest.TestCase):
    @staticmethod
    def _lookup(card_id: int):
        if card_id != 10001110:
            return None
        return SimpleNamespace(
            name="测试卡牌",
            class_id=1,
            class_name="精灵",
            card_type="随从",
            cost=2,
        )

    def test_only_committed_catalog_cards_are_mapped(self) -> None:
        store = VisionSnapshotStore(self._lookup)
        payload = _snapshot(
            [
                _card("track-1"),
                _card("track-2", status="unknown"),
                _card("track-3", temporal_status="provisional"),
            ]
        )

        receipt = store.ingest(payload)
        state = store.state()

        self.assertEqual(receipt["accepted_count"], 1)
        self.assertEqual(receipt["unknown_count"], 1)
        self.assertEqual(receipt["provisional_count"], 1)
        self.assertEqual(state["mapping"]["accepted_cards"][0]["name"], "测试卡牌")
        self.assertFalse(state["policy_bridge"]["ready"])
        self.assertFalse(state["policy_bridge"]["engine_state_mutated"])
        self.assertIn(
            "missing_capability:legal_actions",
            state["policy_bridge"]["blockers"],
        )

    def test_catalog_miss_is_visible_and_never_promoted(self) -> None:
        store = VisionSnapshotStore(self._lookup)
        receipt = store.ingest(_snapshot([_card("track-miss", card_id="99999999")]))

        self.assertEqual(receipt["accepted_count"], 0)
        self.assertEqual(receipt["catalog_misses"], ["99999999"])
        self.assertIn("catalog_card_id_miss", receipt["policy_blockers"])

    def test_invalid_unknown_card_cannot_smuggle_a_winner(self) -> None:
        payload = _snapshot([_card("track-unknown", status="unknown")])
        payload["cards"][0]["canonical_card_id"] = "10001110"

        with self.assertRaisesRegex(ValueError, "must be null"):
            validate_card_snapshot(payload)

    def test_latest_validated_snapshot_is_atomically_persisted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            latest = Path(directory) / "bridge" / "latest.json"
            store = VisionSnapshotStore(self._lookup, latest_path=latest)
            store.ingest(_snapshot([_card("track-1")]))

            persisted = json.loads(latest.read_text(encoding="utf-8"))
            self.assertEqual(
                persisted["source_snapshot"]["snapshot_id"],
                "desktop-session:00000002",
            )
            self.assertEqual(persisted["mapping"]["accepted_count"], 1)


class VisionBridgeHTTPTests(unittest.TestCase):
    def test_snapshot_post_and_state_get_form_a_local_bridge(self) -> None:
        definition = SimpleNamespace(
            name="测试卡牌",
            class_id=1,
            class_name="精灵",
            card_type="随从",
            cost=2,
        )
        store = VisionSnapshotStore(
            lambda card_id: definition if card_id == 10001110 else None
        )
        server = build_server(
            SimpleNamespace(),
            host="127.0.0.1",
            port=0,
            vision_store=store,
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            body = json.dumps(_snapshot([_card("track-http")])).encode("utf-8")
            request = urllib.request.Request(
                f"{base}/api/vision/snapshot",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=5) as response:
                receipt = json.load(response)
                self.assertEqual(response.status, 202)
            with urllib.request.urlopen(
                f"{base}/api/vision/state", timeout=5
            ) as response:
                state = json.load(response)

            self.assertTrue(receipt["ok"])
            self.assertTrue(state["connected"])
            self.assertEqual(state["mapping"]["accepted_count"], 1)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
