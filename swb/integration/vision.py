from __future__ import annotations

import json
import math
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping


VISION_CARD_SNAPSHOT_KIND = "swb-vision-card-snapshot"
VISION_CARD_SNAPSHOT_SCHEMA_VERSION = 1
MAX_CARDS_PER_SNAPSHOT = 64
MAX_CANDIDATES_PER_CARD = 10
POLICY_REQUIRED_CAPABILITIES = (
    "scene",
    "side",
    "zone",
    "runtime_stats",
    "resources",
    "legal_actions",
)


def _required_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _integer(value: Any, label: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def _number(
    value: Any,
    label: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be a finite number")
    if minimum is not None and result < minimum:
        raise ValueError(f"{label} must be >= {minimum}")
    if maximum is not None and result > maximum:
        raise ValueError(f"{label} must be <= {maximum}")
    return result


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _vector(
    value: Any,
    label: str,
    *,
    length: int,
    minimum: float | None = None,
    maximum: float | None = None,
) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{label} must contain {length} numbers")
    return [
        _number(
            item,
            f"{label}[{index}]",
            minimum=minimum,
            maximum=maximum,
        )
        for index, item in enumerate(value)
    ]


def _card_id(value: Any, label: str) -> str:
    result = _required_string(value, label)
    if not result.isdigit():
        raise ValueError(f"{label} must contain decimal digits")
    return result


def _normalize_candidate(value: Any, label: str) -> dict[str, Any]:
    candidate = _mapping(value, label)
    return {
        "canonical_card_id": _card_id(
            candidate.get("canonical_card_id"),
            f"{label}.canonical_card_id",
        ),
        "asset_id": _required_string(candidate.get("asset_id"), f"{label}.asset_id"),
        "variant": str(candidate.get("variant") or "unknown_variant"),
        "score": _number(
            candidate.get("score"),
            f"{label}.score",
            minimum=-1.0,
            maximum=1.0,
        ),
    }


def _normalize_card(
    value: Any,
    index: int,
    *,
    image_width: int,
    image_height: int,
) -> dict[str, Any]:
    label = f"cards[{index}]"
    card = _mapping(value, label)
    status = _required_string(card.get("status"), f"{label}.status")
    if status not in {"matched", "unknown"}:
        raise ValueError(f"{label}.status must be matched or unknown")
    temporal_status = _required_string(
        card.get("temporal_status"), f"{label}.temporal_status"
    )
    if temporal_status not in {"committed", "provisional", "unknown"}:
        raise ValueError(
            f"{label}.temporal_status must be committed, provisional, or unknown"
        )
    bbox = _vector(card.get("bbox_xywh"), f"{label}.bbox_xywh", length=4)
    if bbox[0] < 0 or bbox[1] < 0 or bbox[2] <= 0 or bbox[3] <= 0:
        raise ValueError(f"{label}.bbox_xywh is outside the captured image")
    if bbox[0] + bbox[2] > image_width + 1 or bbox[1] + bbox[3] > image_height + 1:
        raise ValueError(f"{label}.bbox_xywh is outside the captured image")
    normalized_bbox = _vector(
        card.get("bbox_normalized"),
        f"{label}.bbox_normalized",
        length=4,
        minimum=0.0,
        maximum=1.0,
    )
    if normalized_bbox[2] <= 0 or normalized_bbox[3] <= 0:
        raise ValueError(f"{label}.bbox_normalized has an empty extent")
    candidates_value = card.get("candidates")
    if not isinstance(candidates_value, list):
        raise ValueError(f"{label}.candidates must be an array")
    if len(candidates_value) > MAX_CANDIDATES_PER_CARD:
        raise ValueError(f"{label}.candidates exceeds the contract limit")
    candidates = [
        _normalize_candidate(candidate, f"{label}.candidates[{candidate_index}]")
        for candidate_index, candidate in enumerate(candidates_value)
    ]
    canonical_card_id = card.get("canonical_card_id")
    if status == "matched":
        canonical_card_id = _card_id(
            canonical_card_id,
            f"{label}.canonical_card_id",
        )
        if not candidates or candidates[0]["canonical_card_id"] != canonical_card_id:
            raise ValueError(f"{label} winner does not match the first candidate")
    elif canonical_card_id is not None:
        raise ValueError(f"{label}.canonical_card_id must be null for unknown cards")
    return {
        "track_id": _required_string(card.get("track_id"), f"{label}.track_id"),
        "bbox_xywh": bbox,
        "bbox_normalized": normalized_bbox,
        "status": status,
        "temporal_status": temporal_status,
        "canonical_card_id": canonical_card_id,
        "name_zh_cn": (
            None if card.get("name_zh_cn") is None else str(card["name_zh_cn"])
        ),
        "asset_id": None if card.get("asset_id") is None else str(card["asset_id"]),
        "variant": None if card.get("variant") is None else str(card["variant"]),
        "detector_confidence": _number(
            card.get("detector_confidence"),
            f"{label}.detector_confidence",
            minimum=0.0,
            maximum=1.0,
        ),
        "top1_score": _number(
            card.get("top1_score"),
            f"{label}.top1_score",
            minimum=-1.0,
            maximum=1.0,
        ),
        "top1_top2_margin": _number(
            card.get("top1_top2_margin"),
            f"{label}.top1_top2_margin",
            minimum=-2.0,
            maximum=2.0,
        ),
        "candidates": candidates,
    }


def validate_card_snapshot(payload: Any) -> dict[str, Any]:
    source = _mapping(payload, "snapshot")
    if source.get("schema_version") != VISION_CARD_SNAPSHOT_SCHEMA_VERSION:
        raise ValueError("unsupported Vision card snapshot schema version")
    if source.get("snapshot_kind") != VISION_CARD_SNAPSHOT_KIND:
        raise ValueError("unsupported Vision snapshot kind")
    committed = source.get("committed")
    if not isinstance(committed, bool):
        raise ValueError("committed must be a boolean")
    status = _required_string(source.get("status"), "status")
    if status not in {"confirmed", "provisional"}:
        raise ValueError("status must be confirmed or provisional")
    if committed and status != "confirmed":
        raise ValueError("a committed snapshot must have confirmed status")
    capture = _mapping(source.get("capture"), "capture")
    region = _vector(capture.get("region_xywh"), "capture.region_xywh", length=4)
    if region[2] < 32 or region[3] < 32:
        raise ValueError("capture region must be at least 32x32 pixels")
    image_size = _vector(
        capture.get("image_size"), "capture.image_size", length=2, minimum=1
    )
    image_width, image_height = (round(value) for value in image_size)
    if image_size != [float(image_width), float(image_height)]:
        raise ValueError("capture.image_size must contain integers")
    if image_width != round(region[2]) or image_height != round(region[3]):
        raise ValueError("capture image size must match capture region")
    producer = _mapping(source.get("producer"), "producer")
    models = _mapping(producer.get("models"), "producer.models")
    capabilities_value = _mapping(source.get("capabilities"), "capabilities")
    capabilities: dict[str, bool] = {}
    for key, value in capabilities_value.items():
        if not isinstance(key, str) or not isinstance(value, bool):
            raise ValueError("capabilities must map string names to booleans")
        capabilities[key] = value
    cards_value = source.get("cards")
    if not isinstance(cards_value, list):
        raise ValueError("cards must be an array")
    if len(cards_value) > MAX_CARDS_PER_SNAPSHOT:
        raise ValueError("cards exceeds the contract limit")
    cards = [
        _normalize_card(
            card,
            index,
            image_width=image_width,
            image_height=image_height,
        )
        for index, card in enumerate(cards_value)
    ]
    track_ids = [card["track_id"] for card in cards]
    if len(track_ids) != len(set(track_ids)):
        raise ValueError("track_id must be unique within one snapshot")
    return {
        "schema_version": VISION_CARD_SNAPSHOT_SCHEMA_VERSION,
        "snapshot_kind": VISION_CARD_SNAPSHOT_KIND,
        "snapshot_id": _required_string(source.get("snapshot_id"), "snapshot_id"),
        "captured_at_unix_seconds": _number(
            source.get("captured_at_unix_seconds"),
            "captured_at_unix_seconds",
            minimum=0.0,
        ),
        "status": status,
        "committed": committed,
        "catalog_version": _required_string(
            source.get("catalog_version"), "catalog_version"
        ),
        "producer": {
            "name": _required_string(producer.get("name"), "producer.name"),
            "models": {
                "detector": _required_string(
                    models.get("detector"), "producer.models.detector"
                ),
                "resolver": _required_string(
                    models.get("resolver"), "producer.models.resolver"
                ),
                "gate": _required_string(models.get("gate"), "producer.models.gate"),
            },
        },
        "capture": {
            "frame_index": _integer(
                capture.get("frame_index"), "capture.frame_index"
            ),
            "region_xywh": [round(value) for value in region],
            "image_size": [image_width, image_height],
        },
        "capabilities": capabilities,
        "cards": cards,
    }


class VisionSnapshotStore:
    """Validate Vision output without mutating a deterministic GameState."""

    def __init__(
        self,
        card_lookup: Callable[[int], Any | None],
        *,
        latest_path: str | Path | None = None,
    ) -> None:
        self.card_lookup = card_lookup
        self.latest_path = None if latest_path is None else Path(latest_path)
        self._lock = threading.RLock()
        self._latest: dict[str, Any] | None = None

    def ingest(self, payload: Any) -> dict[str, Any]:
        snapshot = validate_card_snapshot(payload)
        received_at = time.time()
        accepted_cards: list[dict[str, Any]] = []
        provisional_count = 0
        unknown_count = 0
        catalog_misses: list[str] = []
        for card in snapshot["cards"]:
            if card["status"] != "matched":
                unknown_count += 1
                continue
            if card["temporal_status"] != "committed":
                provisional_count += 1
                continue
            card_id = str(card["canonical_card_id"])
            definition = self.card_lookup(int(card_id))
            if definition is None:
                catalog_misses.append(card_id)
                continue
            accepted_cards.append(
                {
                    "track_id": card["track_id"],
                    "card_id": card_id,
                    "name": str(definition.name),
                    "class_id": int(definition.class_id),
                    "class_name": str(definition.class_name),
                    "card_type": str(definition.card_type),
                    "cost": int(definition.cost),
                    "asset_id": card["asset_id"],
                    "variant": card["variant"],
                    "bbox_normalized": card["bbox_normalized"],
                    "detector_confidence": card["detector_confidence"],
                    "resolver_score": card["top1_score"],
                }
            )
        blockers = [
            f"missing_capability:{name}"
            for name in POLICY_REQUIRED_CAPABILITIES
            if not snapshot["capabilities"].get(name, False)
        ]
        if not snapshot["committed"]:
            blockers.append("snapshot_not_committed")
        if catalog_misses:
            blockers.append("catalog_card_id_miss")
        mapped = {
            "received_at_unix_seconds": received_at,
            "source_snapshot": snapshot,
            "mapping": {
                "accepted_cards": accepted_cards,
                "accepted_count": len(accepted_cards),
                "provisional_count": provisional_count,
                "unknown_count": unknown_count,
                "catalog_misses": sorted(set(catalog_misses)),
            },
            "policy_bridge": {
                "ready": not blockers,
                "blockers": blockers,
                "engine_state_mutated": False,
            },
        }
        with self._lock:
            self._latest = mapped
            if self.latest_path is not None:
                self._write_latest(mapped)
        return {
            "ok": True,
            "snapshot_id": snapshot["snapshot_id"],
            "accepted_count": len(accepted_cards),
            "provisional_count": provisional_count,
            "unknown_count": unknown_count,
            "catalog_misses": sorted(set(catalog_misses)),
            "policy_ready": not blockers,
            "policy_blockers": blockers,
        }

    def state(self) -> dict[str, Any]:
        with self._lock:
            if self._latest is None:
                return {
                    "connected": False,
                    "snapshot": None,
                    "mapping": None,
                    "policy_bridge": {
                        "ready": False,
                        "blockers": ["no_vision_snapshot"],
                        "engine_state_mutated": False,
                    },
                }
            latest = json.loads(json.dumps(self._latest, ensure_ascii=False))
        return {
            "connected": True,
            "received_at_unix_seconds": latest["received_at_unix_seconds"],
            "snapshot": latest["source_snapshot"],
            "mapping": latest["mapping"],
            "policy_bridge": latest["policy_bridge"],
        }

    def _write_latest(self, payload: dict[str, Any]) -> None:
        assert self.latest_path is not None
        self.latest_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.latest_path.with_name(
            f".{self.latest_path.name}.{uuid.uuid4().hex}.tmp"
        )
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.latest_path)
