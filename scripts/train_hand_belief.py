from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn

from swb.search.hand_belief import (
    HAND_BELIEF_SCHEMA_VERSION,
    HandBeliefNetwork,
    uniform_presence_probabilities,
)


@dataclass(frozen=True)
class HandBeliefMetrics:
    sample_count: int
    brier: float
    log_loss: float
    top_k_recall: float

    def as_dict(self) -> dict[str, int | float]:
        return {
            "sample_count": self.sample_count,
            "brier": self.brier,
            "log_loss": self.log_loss,
            "top_k_recall": self.top_k_recall,
        }


def split_game_ids(
    game_ids: np.ndarray,
    *,
    validation_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    unique = sorted(int(value) for value in np.unique(game_ids))
    if len(unique) < 2:
        raise ValueError("hand-belief training requires at least two games")
    rng = random.Random(seed)
    rng.shuffle(unique)
    validation_games = max(1, round(len(unique) * validation_fraction))
    validation_games = min(validation_games, len(unique) - 1)
    validation_set = set(unique[:validation_games])
    validation_mask = np.asarray(
        [int(value) in validation_set for value in game_ids],
        dtype=np.bool_,
    )
    train_indices = np.flatnonzero(~validation_mask)
    validation_indices = np.flatnonzero(validation_mask)
    if not len(train_indices) or not len(validation_indices):
        raise ValueError("game-level split produced an empty partition")
    return train_indices, validation_indices


def _uniform_batch_probabilities(
    counts: np.ndarray,
    hand_sizes: np.ndarray,
) -> np.ndarray:
    return np.stack(
        [
            uniform_presence_probabilities(row, int(hand_size))
            for row, hand_size in zip(counts, hand_sizes)
        ]
    )


def probability_metrics(
    probabilities: np.ndarray,
    labels: np.ndarray,
    available_counts: np.ndarray,
    hand_sizes: np.ndarray,
) -> HandBeliefMetrics:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    available = np.asarray(available_counts) > 0
    if probabilities.shape != labels.shape or labels.shape != available.shape:
        raise ValueError("probabilities, labels, and availability must align")
    if probabilities.shape[0] != len(hand_sizes):
        raise ValueError("hand_sizes must contain one value per sample")
    # Vocabulary index zero is padding, never a card.
    available[:, 0] = False
    if not bool(available.any()):
        raise ValueError("metric batch has no available cards")
    clipped = np.clip(probabilities, 1e-7, 1.0 - 1e-7)
    errors = probabilities[available] - labels[available]
    log_terms = -(
        labels[available] * np.log(clipped[available])
        + (1.0 - labels[available]) * np.log(1.0 - clipped[available])
    )
    recalls: list[float] = []
    for row_probabilities, row_labels, row_available, hand_size in zip(
        probabilities,
        labels,
        available,
        hand_sizes,
    ):
        candidates = np.flatnonzero(row_available)
        true_cards = int(row_labels[candidates].sum())
        if true_cards == 0:
            continue
        k = min(max(int(hand_size), 1), len(candidates))
        ranked = sorted(
            candidates,
            key=lambda index: (-row_probabilities[index], int(index)),
        )[:k]
        recalls.append(float(row_labels[ranked].sum()) / true_cards)
    return HandBeliefMetrics(
        sample_count=int(probabilities.shape[0]),
        brier=float(np.mean(np.square(errors))),
        log_loss=float(np.mean(log_terms)),
        top_k_recall=float(np.mean(recalls)) if recalls else 0.0,
    )


def _predict(
    model: HandBeliefNetwork,
    arrays: dict[str, np.ndarray],
    indices: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    outputs: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            rows = indices[start : start + batch_size]
            logits = model(
                torch.from_numpy(arrays["observations"][rows]).to(device),
                torch.from_numpy(arrays["card_indices"][rows]).to(device),
                torch.from_numpy(arrays["available_counts"][rows]).to(device),
                torch.from_numpy(arrays["hand_sizes"][rows]).to(device),
            )
            outputs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(outputs, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and validate a public-information opponent-hand model"
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--card-embedding-dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260816)
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        parser.error("--epochs and --batch-size must be positive")
    if not 0.0 < args.validation_fraction < 1.0:
        parser.error("--validation-fraction must be between zero and one")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    with np.load(args.dataset, allow_pickle=False) as payload:
        required = {
            "observations",
            "card_indices",
            "available_counts",
            "hand_sizes",
            "hand_presence",
            "game_ids",
            "card_vocabulary",
        }
        missing = required.difference(payload.files)
        if missing:
            raise ValueError(f"dataset is missing arrays: {sorted(missing)}")
        arrays = {name: payload[name] for name in required}
    sample_count = int(arrays["observations"].shape[0])
    if any(array.shape[0] != sample_count for name, array in arrays.items() if name != "card_vocabulary"):
        raise ValueError("dataset arrays do not contain the same sample count")
    train_indices, validation_indices = split_game_ids(
        arrays["game_ids"],
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    device = torch.device(args.device)
    model = HandBeliefNetwork(
        observation_size=int(arrays["observations"].shape[1]),
        card_slot_count=int(arrays["card_indices"].shape[1]),
        vocabulary_size=int(arrays["available_counts"].shape[1]),
        hidden_size=args.hidden_size,
        card_embedding_dim=args.card_embedding_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-4,
    )
    loss_function = nn.BCEWithLogitsLoss(reduction="none")
    batch_generator = torch.Generator(device="cpu")
    batch_generator.manual_seed(args.seed)
    epoch_losses: list[float] = []
    for _epoch in range(args.epochs):
        order = train_indices[
            torch.randperm(len(train_indices), generator=batch_generator).numpy()
        ]
        losses: list[float] = []
        model.train()
        for start in range(0, len(order), args.batch_size):
            rows = order[start : start + args.batch_size]
            counts = torch.from_numpy(arrays["available_counts"][rows]).to(device)
            logits = model(
                torch.from_numpy(arrays["observations"][rows]).to(device),
                torch.from_numpy(arrays["card_indices"][rows]).to(device),
                counts,
                torch.from_numpy(arrays["hand_sizes"][rows]).to(device),
            )
            labels = torch.from_numpy(arrays["hand_presence"][rows]).to(
                device=device,
                dtype=torch.float32,
            )
            mask = counts.gt(0)
            mask[:, 0] = False
            loss = loss_function(logits, labels)[mask].mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        epoch_losses.append(float(np.mean(losses)))

    learned_probabilities = _predict(
        model,
        arrays,
        validation_indices,
        batch_size=args.batch_size,
        device=device,
    )
    validation_counts = arrays["available_counts"][validation_indices]
    validation_sizes = arrays["hand_sizes"][validation_indices]
    validation_labels = arrays["hand_presence"][validation_indices]
    uniform_probabilities = _uniform_batch_probabilities(
        validation_counts,
        validation_sizes,
    )
    learned_metrics = probability_metrics(
        learned_probabilities,
        validation_labels,
        validation_counts,
        validation_sizes,
    )
    uniform_metrics = probability_metrics(
        uniform_probabilities,
        validation_labels,
        validation_counts,
        validation_sizes,
    )
    beats_uniform = (
        learned_metrics.brier < uniform_metrics.brier
        and learned_metrics.log_loss < uniform_metrics.log_loss
    )
    dimensions = {
        "observation_size": model.observation_size,
        "card_slot_count": model.card_slot_count,
        "vocabulary_size": model.vocabulary_size,
        "hidden_size": model.hidden_size,
        "card_embedding_dim": model.card_embedding_dim,
    }
    checkpoint = {
        "schema_version": HAND_BELIEF_SCHEMA_VERSION,
        "model_state": model.state_dict(),
        "dimensions": dimensions,
        "card_vocabulary": arrays["card_vocabulary"].tolist(),
        "dataset": str(args.dataset),
        "seed": args.seed,
        "validation": {
            "learned": learned_metrics.as_dict(),
            "uniform_baseline": uniform_metrics.as_dict(),
            "beats_uniform": beats_uniform,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.output)
    report_path = args.report or args.output.with_suffix(".json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": HAND_BELIEF_SCHEMA_VERSION,
        "report_kind": "hand_belief_training",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(args.dataset),
        "checkpoint": str(args.output),
        "seed": args.seed,
        "split": {
            "method": "game_id",
            "train_games": int(len(np.unique(arrays["game_ids"][train_indices]))),
            "validation_games": int(len(np.unique(arrays["game_ids"][validation_indices]))),
            "train_samples": int(len(train_indices)),
            "validation_samples": int(len(validation_indices)),
        },
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "epoch_losses": epoch_losses,
        },
        "validation": checkpoint["validation"],
        "admission_rule": (
            "use for MCTS only when learned Brier and log loss both beat the "
            "uniform known-deck baseline on held-out games"
        ),
    }
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
