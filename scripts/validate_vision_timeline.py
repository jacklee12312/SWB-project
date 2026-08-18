from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping

import swb.integration.vision_reconstruction as vision_reconstruction_module
from swb.db.repository import CardRepository
from swb.engine.card_rules import RuleBook
from swb.engine.environment import ShadowverseEnv
from swb.integration.vision_reconstruction import (
    VisionMatchEvidence,
    validate_timeline_file,
)
from swb.rl.runtime import hash_rule_directory


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.",
        dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _json_bytes(value: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def _jsonl_bytes(rows: Iterable[Mapping[str, Any]]) -> bytes:
    return b"".join(
        (
            json.dumps(
                dict(row),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")
        for row in rows
    )


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _timeline_root(path: str | Path) -> Path:
    candidate = Path(path).resolve()
    root = candidate.parent if candidate.name == "manifest.json" else candidate
    if not (root / "manifest.json").is_file():
        raise FileNotFoundError(root / "manifest.json")
    return root


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate Vision action candidates against QR-proven decks and the "
            "rules engine without claiming a full hidden-state replay."
        )
    )
    parser.add_argument("--timeline-run", type=Path, required=True)
    parser.add_argument("--match-evidence", type=Path, required=True)
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("data/cards.sqlite3"),
    )
    parser.add_argument(
        "--rule-directory",
        type=Path,
        default=ShadowverseEnv.DEFAULT_RULE_DIRECTORY,
    )
    parser.add_argument("--output-root", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    timeline_root = _timeline_root(args.timeline_run)
    timeline_manifest_path = timeline_root / "manifest.json"
    timeline_manifest = _load_json(timeline_manifest_path)
    timeline_name = str(
        (timeline_manifest.get("outputs") or {}).get("timeline") or "timeline.jsonl"
    )
    timeline_path = timeline_root / Path(timeline_name).name
    if not timeline_path.is_file():
        raise FileNotFoundError(timeline_path)
    repository = CardRepository(args.database.resolve())
    evidence = VisionMatchEvidence.load(args.match_evidence, repository)
    timeline_source = Path(
        str((timeline_manifest.get("inputs") or {}).get("source_video") or "")
    ).resolve()
    if timeline_source != evidence.source_video:
        raise ValueError("timeline and match evidence reference different source videos")
    rule_directory = args.rule_directory.resolve()
    rulebook = RuleBook.from_directory(rule_directory)
    results = validate_timeline_file(
        evidence,
        timeline_path,
        repository=repository,
        rulebook=rulebook,
    )
    state_run_value = str(
        (timeline_manifest.get("inputs") or {}).get("state_run") or ""
    )
    state_run = Path(state_run_value).resolve() if state_run_value else None
    accepted = []
    for result in results:
        if not result["local_engine_validation_passed"]:
            continue
        evidence_image: dict[str, str] | None = None
        state_frame_index = result.get("state_frame_index")
        if state_run is not None and isinstance(state_frame_index, int):
            candidate_path = (
                state_run / "evidence" / f"frame-{state_frame_index:09d}.jpg"
            )
            if candidate_path.is_file():
                evidence_image = {
                    "path": str(candidate_path),
                    "sha256": _sha256(candidate_path),
                }
        accepted.append(
            {
                **result,
                "match_evidence_id": evidence.evidence_id,
                "source_video": str(evidence.source_video),
                "visible_evidence_image": evidence_image,
            }
        )
    semantic = {
        "schema_version": 1,
        "timeline_manifest_sha256": _sha256(timeline_manifest_path),
        "timeline_sha256": _sha256(timeline_path),
        "match_evidence_sha256": _sha256(evidence.source_path),
        "database_sha256": _sha256(args.database.resolve()),
        "rule_directory_sha256": hash_rule_directory(rule_directory),
        "validator_source_sha256": hashlib.sha256(
            (
                _sha256(Path(__file__).resolve())
                + _sha256(Path(vision_reconstruction_module.__file__).resolve())
            ).encode("ascii")
        ).hexdigest(),
    }
    run_id = "engine-validation-" + hashlib.sha256(
        json.dumps(semantic, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:20]
    run_root = args.output_root.resolve() / run_id
    validations_path = run_root / "candidate-validations.jsonl"
    accepted_path = run_root / "engine-validated-actions.jsonl"
    _atomic_write(validations_path, _jsonl_bytes(results))
    _atomic_write(accepted_path, _jsonl_bytes(accepted))
    manifest = {
        **semantic,
        "run_id": run_id,
        "description": (
            "Local engine validation of Vision action candidates from visible "
            "checkpoints and QR-proven exact-rule decks"
        ),
        "inputs": {
            "timeline_run": str(timeline_root),
            "timeline": str(timeline_path),
            "match_evidence": str(evidence.source_path),
            "source_video": str(evidence.source_video),
            "database": str(args.database.resolve()),
            "rule_directory": str(rule_directory),
            "deck_hashes": dict(evidence.deck_hashes),
            "deck_source_images": {
                side: {
                    "path": str(evidence.deck_image_paths[side]),
                    "sha256": evidence.deck_image_hashes[side],
                }
                for side in evidence.side_to_player_index
            },
        },
        "outputs": {
            "candidate_validations": validations_path.name,
            "candidate_validations_sha256": _sha256(validations_path),
            "engine_validated_actions": accepted_path.name,
            "engine_validated_actions_sha256": _sha256(accepted_path),
        },
        "summary": {
            "candidate_count": len(results),
            "local_engine_validation_passed": len(accepted),
            "rejected_or_ambiguous": len(results) - len(accepted),
        },
        "capabilities": {
            "deck_qr_verified": True,
            "deck_rule_coverage_exact": True,
            "legal_command_enumeration": True,
            "engine_command_execution": True,
            "visible_delta_comparison": True,
            "full_hidden_state_replay": False,
        },
        "contract": {
            "engine_validation": True,
            "engine_state_mutated": False,
            "full_hidden_state_known": False,
            "training_eligible": False,
            "unknown_is_valid": True,
            "scope": (
                "unique legal command and visible-delta validation on a "
                "deck-consistent reconstructed checkpoint"
            ),
        },
    }
    manifest_path = run_root / "manifest.json"
    _atomic_write(manifest_path, _json_bytes(manifest))
    print(
        f"run={run_id} candidates={len(results)} "
        f"engine_validated={len(accepted)}"
    )
    print(f"manifest={manifest_path}")
    print(f"accepted={accepted_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
