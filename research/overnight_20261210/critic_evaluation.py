"""Compare a frozen perspective critic to realized signed, discounted terminal returns."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evaluate import load_weights
from model import card_features
from runtime import Matches, core_root, sha
from train import atomic_json

GAMMA = 0.99
HORIZONS = (("1-8", 0, 7), ("9-32", 8, 31), ("33+", 32, 10000))


def score_episode(seats, predictions, terminal_reward):
    predictions = np.asarray(predictions)
    seats = np.asarray(seats)
    remaining = np.arange(len(seats) - 1, -1, -1)
    terminal_for_acting_seat = np.where(seats == seats[-1], terminal_reward, -terminal_reward)
    target = np.power(GAMMA, remaining) * terminal_for_acting_seat
    assert target[-1] == terminal_reward
    rows = {}
    for name, low, high in (("all", 0, 10000), *HORIZONS):
        take = (remaining >= low) & (remaining <= high)
        if not take.any():
            continue
        pred, true = predictions[take], target[take]
        rows[name] = dict(n=int(take.sum()), mse=float(np.mean((pred-true)**2)), zero_mse=float(np.mean(true**2)),
                          bias=float(np.mean(pred-true)), pred_mean=float(pred.mean()), target_mean=float(true.mean()))
    return rows


def run(checkpoint, out, trials):
    torch.set_num_threads(2)
    printed = card_features(json.loads((core_root() / "data/bundle.json").read_bytes()))
    model, update = load_weights(checkpoint, printed, "cpu")
    version = getattr(model, "observation_version", 4)
    pairs = [(a,b) for a in range(7) for b in range(7)]
    games = []
    for trial in range(trials):
        seeds = [18375131 + 10007*trial + 337*i for i in range(len(pairs))]
        env = Matches(73, len(pairs), 2, pairs=pairs, seeds=seeds, observation_version=version)
        choosers = [np.random.default_rng(s + 708011) for s in seeds]
        seats = [[] for _ in pairs]
        predictions = [[] for _ in pairs]
        active = np.ones(len(pairs), dtype=bool)
        for _ in range(2000):
            ids = np.flatnonzero(active)
            if not len(ids):
                break
            actions = env.mask.argmax(1).astype(np.int64)
            with torch.inference_mode():
                logits, values = model(torch.from_numpy(env.obs[ids]))
                probabilities = logits.masked_fill(~torch.from_numpy(env.mask[ids]).bool(), -torch.inf).softmax(-1).numpy()
            for i, probability, value in zip(ids, probabilities, values.tolist()):
                legal = np.flatnonzero(env.mask[i])
                cumulative = np.cumsum(probability[legal], dtype=np.float64)
                # Normalize for roundoff. The continuous variate advances only for this active game.
                ix = int(np.searchsorted(cumulative, choosers[i].random() * cumulative[-1], side="right"))
                actions[i] = legal[ix]
                seats[i].append(int(env.seat[i]))
                predictions[i].append(value)
            env.step(actions)
            for i in np.flatnonzero(active & env.done.astype(bool)):
                reward = float(env.reward[i])
                games.append(dict(pair=pairs[i], seed=seeds[i], decisions=len(seats[i]), terminal_reward=reward,
                                  end_actor=seats[i][-1], bins=score_episode(seats[i], predictions[i], reward)))
                active[i] = False
        assert not active.any()
    result = {}
    for name, _, _ in (("all",0,10000), *HORIZONS):
        used = [r for r in games if name in r["bins"]]
        by_pair = {p: [r["bins"][name] for r in used if r["pair"] == p] for p in pairs}
        def average(k):
            return float(np.mean([r["bins"][name][k] for r in used]))
        # Each game has equal weight. Resample games within each fixed ordered matchup.
        rng = np.random.default_rng(18017)
        summed = np.zeros(4000)
        for rows in by_pair.values():
            if rows:
                diffs = np.array([v["mse"]-v["zero_mse"] for v in rows])
                summed += diffs[rng.integers(len(rows), size=(len(summed),len(rows)))].sum(1)
        result[name] = dict(games=len(used),decisions=sum(r["bins"][name]["n"] for r in used),
                            mse=average("mse"),zero_mse=average("zero_mse"),mean_bias=average("bias"),
                            difference=average("mse")-average("zero_mse"),
                            difference_paired_95=np.quantile(summed/len(used),[.025,.975]).tolist())
    atomic_json(out,dict(checkpoint_sha=sha(checkpoint),update=update,gamma=GAMMA,observation_version=version,
                         policy="same frozen policy sampled for both seats at temperature 1", games=len(games),
                         zero_reward_endings=sum(g["terminal_reward"]==0 for g in games),results=result,cases=games))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--trials",type=int,default=4)
    args=p.parse_args()
    assert args.trials>0
    run(args.checkpoint,args.out,args.trials)
