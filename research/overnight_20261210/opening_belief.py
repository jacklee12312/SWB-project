"""Bayes update for a public Extra PP decision under explicit, reproducible opponent policies."""
import argparse
from collections import Counter
import json
from math import comb
from pathlib import Path
import random

from opening_information import indices
from runtime import core_root, load_engine
from train import atomic_json


def no_hit(population, successes, hand):
    return comb(population - successes, hand) / comb(population, hand)


def belief_table(population, twos, zoes, hand, rho):
    """Known closed deck, disjoint target/trigger cards, and P(spend|two)=rho."""
    miss_two = no_hit(population, twos, hand)
    miss_zoe = no_hit(population, zoes, hand)
    miss_both = no_hit(population, twos + zoes, hand)
    two = 1 - miss_two
    zoe = 1 - miss_zoe
    joint = 1 - miss_two - miss_zoe + miss_both
    spend = rho * two
    return {
        "prior": {"two": two, "zoe": zoe},
        "spend": {"mass": spend, "two": 1.0, "zoe": joint / two} if spend else None,
        "end": {"mass": 1 - spend, "two": (two - spend) / (1 - spend),
                "zoe": (zoe - rho * joint) / (1 - spend)}
    }


def run(out, starts):
    fixture = json.loads((core_root() / "data/decks/fixtures.json").read_bytes())
    cards = json.loads((core_root() / "data/bundle.json").read_bytes())["cards"]
    by_index = {i + 1: c for i, c in enumerate(cards)}
    two_ids = {c["card_id"] for c in cards if c["cost"] == 2}
    zoe_id = 10444120
    assert zoe_id not in two_ids
    rune = next(d for d in fixture if d["class_id"] == 3)
    dragon = next(d for d in fixture if d["class_id"] == 4)
    ids = dragon["card_ids"]
    engine = load_engine()
    game = engine.Game(rune["card_ids"], 3, ids, 4, 1)
    game.set_pov_recording(True)
    start_seed = 35415913
    policies = (0.0, 0.5, 1.0)
    totals = {(r, act): Counter() for r in policies for act in ("spend", "end")}
    sizes = Counter()
    witnesses = []
    for seed in range(start_seed, start_seed + starts):
        game.reset(seed)
        if game.decision_player != 0:
            continue
        for rho in policies:
            if rho:
                game.reset(seed)
            for seat in (0, 1):
                assert game.decision_player == seat
                keep = next(i for i, legal in enumerate(game.mask()) if legal)
                if not witnesses:
                    assert json.loads(engine.describe_action(game, keep))["option"]["option_id"] == "mulligan:0"
                game.step(keep)
            assert game.decision_player == 0 and game.mask()[0]
            game.step(0)
            assert game.decision_player == 1 and game.mask()[0] and game.mask()[111]
            # The acting Dragon uses only its own hand. Rune's predictor sees its public decision.
            hand = [by_index[i]["card_id"] for i in indices(game.observation_v6(1))]
            if rho == 0:
                sizes[len(hand)] += 1
            two = bool(two_ids.intersection(hand))
            zoe = zoe_id in hand
            spend = two and random.Random(seed + 331871).random() < rho
            game.step(111 if spend else 0)
            observation = json.loads(game.player_information(0))
            # Activation makes an extra PP available. Spending happens later on card payment.
            # The activation is visible in the non-acting player's resource snapshot.
            active = observation["active_player"] == 1
            if active:
                assert observation["opponent"]["pp"] == observation["opponent"]["max_pp"] + 1
            else:
                assert any(e["owner"] == 1 and e["kind"] == "turn_ended" for e in observation["observed_events"])
            seen = "extra_pp_activated" if active else "turn_ended"
            assert active == spend
            key = "spend" if spend else "end"
            row = totals[rho, key]
            row.update(games=1, two=int(two), zoe=int(zoe))
            if len(witnesses) < 9:
                witnesses.append(dict(seed=seed, rho=rho, public_event=seen, hidden_label_two=two, hidden_label_zoe=zoe))
    assert len(sizes) == 1 and sum(sizes.values()) > 0
    hand_size = next(iter(sizes))
    records = []
    for rho in policies:
        theory = belief_table(len(ids), sum(i in two_ids for i in ids), ids.count(zoe_id), hand_size, rho)
        conditions = []
        for action in ("end", "spend"):
            t = totals[rho, action]
            if not t["games"]:
                assert theory[action] is None
                continue
            n = t["games"]
            for label in ("two", "zoe"):
                k = t[label]
                prior = theory["prior"][label]
                p = theory[action][label]
                def brier(q):
                    return (k * (1 - q)**2 + (n - k) * q**2) / n
                conditions.append(dict(public_action=action, target=label, games=n, positives=k,
                                       empirical=k/n, posterior=p, prior=prior,
                                       empirical_brier_prior=brier(prior), empirical_brier_posterior=brier(p)))
        records.append(dict(conditional_spend_probability=rho, theory=theory, observed=conditions))
    atomic_json(out, dict(starts=starts, first_seed=start_seed, eligible_per_policy=sum(sizes.values()),
                          opening_hand_at_dragons_first_main_action=hand_size, population=len(ids),
                          two_cost_copies=sum(i in two_ids for i in ids), zoe_copies=ids.count(zoe_id),
                          policies=records, witnesses=witnesses,
                          action_labels={"spend": "activate Extra PP before any card payment", "end": "end turn"},
                          scope="Ordinary legal starts with Rune first, both keep all and Rune ends. Dragon activates first-turn Extra PP with stated probability when holding any printed two-cost, otherwise ends immediately. The Rune predictor receives only this public action and the stipulated list/policy. Labels are pre-action and taken from the owner's entitled view. These are controlled opponent models, with no claim about trained policies or live human play."))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--starts", type=int, default=20000)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.out, args.starts)
