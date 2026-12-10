"""Intervene on the whole remaining physical deck via legal normal starts, at the MIUU information set."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from fusion_constructed import game
from hidden_line_robustness import walk
from runtime import core_root, load_engine, sha
from topdeck_information_game import Tree
from train import atomic_json

RAW = Path(__file__).resolve().parent / "raw"
SEED = 14411329
SUFFIXES = 24


def physical(game_state, actor):
    fp = json.loads(game_state.fingerprint())
    deck = fp["state"]["players"][actor].pop("deck")
    return deck, fp


def trace(core, decks, case, expected=None):
    g = game(core, decks, case["seed"])
    history = []
    for index, a in enumerate([*case["prefix"], None]):
        if g.terminated or g.truncated or (a is not None and not g.mask()[a]):
            return None
        # Compare both players' information and the legal actions offered to the decision maker.
        receipt = (g.decision_player, g.mask(), *(hashlib.sha256(g.player_information(s).encode()).digest()
                   for s in (0, 1)), core.describe_action(g, a) if a is not None else None)
        if expected is not None and expected[index] != receipt:
            return None
        history.append(receipt)
        if a is not None:
            g.step(a)
    return g, history


def replace(decks, who, cards):
    modified = decks.copy()
    modified[who] = dict(decks[who], card_ids=cards)
    return modified


def map_indices(core, decks, case, receipts, root_deck, other):
    who = case["actor"]
    original = decks[who]["card_ids"]
    prior = json.loads((RAW / "topdeck-information-game.json").read_bytes())
    selected = next(x for x in prior["cases"] if x["seed"] == SEED)
    first_pair = next(x["swap"] for x in selected["states"] if x["swap"])
    top = next(i for i in first_pair if original[i] == root_deck[-1])
    alternate = next(i for i in first_pair if i != top)
    mapping = {}
    for anchor in (top, alternate):
        for i, card in enumerate(original):
            if i == anchor or card == original[anchor]:
                continue
            swapped = original.copy()
            swapped[anchor], swapped[i] = swapped[i], swapped[anchor]
            out = trace(core, replace(decks, who, swapped), case, receipts)
            if out is None:
                continue
            actual, rest = physical(out[0], who)
            if rest != other or len(actual) != len(root_deck):
                continue
            diff = [j for j, (a, b) in enumerate(zip(root_deck, actual)) if a != b]
            if len(diff) != 2:
                continue
            for slot in diff:
                origin = anchor if root_deck[slot] == original[anchor] and actual[slot] == card else i
                assert mapping.setdefault(slot, origin) == origin
    if len(set(mapping.values())) != len(mapping) or len(mapping) < 12 or len(root_deck)-1 not in mapping:
        raise ValueError(f"Insufficient independently traced deck: {mapping}")
    assert all(original[i] == root_deck[k] for k,i in mapping.items())
    return mapping


def run():
    core = load_engine()
    fixtures = json.loads((core_root() / "data/decks/fixtures.json").read_bytes())
    bank = json.loads((RAW / "mixed-lethal-bank-board.json").read_bytes())
    case = next(c for c in bank["cases"] if c["seed"] == SEED)
    decks = [fixtures[case["own"]], fixtures[case["opponent"]]]
    actor = case["actor"]
    g, history = trace(core, decks, case)
    original, other = physical(g, actor)
    mapping = map_indices(core, decks, case, history, original, other)
    print("Unique original input slots identified:", mapping, flush=True)
    positions = sorted(mapping)
    movable = [original[j] for j in positions]
    counts = Counter(movable)
    rng = random.Random(7719605)
    worlds = []
    rows = []
    for card, copies in sorted(counts.items()):
        seen = set()
        attempted = 0
        while len(seen) < SUFFIXES and attempted < SUFFIXES * 50:
            attempted += 1
            sample = movable.copy()
            sample.remove(card)
            rng.shuffle(sample)
            sample.append(card)
            deck = original.copy()
            for j, value in zip(positions, sample):
                deck[j] = value
            order = tuple(deck)
            if order in seen:
                continue
            start = decks[actor]["card_ids"].copy()
            for j in positions:
                start[mapping[j]] = deck[j]
            out = trace(core, replace(decks, actor, start), case, history)
            if out is None:
                continue
            w = out[0]
            physical_deck, rest = physical(w, actor)
            if physical_deck != deck or rest != other:
                continue
            seen.add(order)
            tree = Tree(actor, include_end=True)
            best, vals = tree.solve([(w, 1)], 4, case["witness"][0], True)
            fixed = walk(w.clone_game(), actor, case["witness"])["won"]
            worlds.append((w, copies))
            rows.append(dict(top=card, weight=copies, input_cards=start, physical_draw_order=list(reversed(deck)),
                             fixed=fixed, oracle=best, winning_first=[a for a, n in vals.items() if n],
                             legal_end_first=vals.get(0), transitions=tree.nodes))
        assert len(seen) == SUFFIXES, (card, attempted, len(seen))
        print(card, "accepted", len(seen), "proposed", attempted, flush=True)
    tree = Tree(actor, include_end=True)
    visible, actions = tree.solve(worlds, 4, case["witness"][0], True)
    mass = len(movable) * SUFFIXES
    fixed = sum(r["weight"] * r["fixed"] for r in rows)
    oracle = sum(r["weight"] * r["oracle"] for r in rows)
    assert fixed <= visible <= oracle <= mass
    atomic_json(RAW / "topdeck-full-tail.json", dict(binding=sha(core.__file__), seed=SEED, horizon=4,
                prior_seed=7719605, sampled_per_identity=SUFFIXES, physical_cards=len(original),
                initial_slot_by_residual_position=mapping, stationary_residual={j:c for j,c in enumerate(original) if j not in mapping},
                movable_physical_cards=len(movable), identities=len(counts), worlds=len(rows),
                compared_both_viewer_boundaries_each=len(history), prior_mass=mass, fixed=fixed,
                visible_best=visible, oracle_best=oracle, root_action_weight=actions,
                shared_tree_transitions=tree.nodes, cases=rows,
                scope="The fixed legal original starting multiset is permuted only in input slots traced into the residual deck. Residual positions without a verified original input slot stay fixed. Each sampled full order is replayed from reset and accepted only if both complete views at each boundary, executable mask and actually chosen command meaning agree, and the remainder of the entire root fingerprint including the RNG is unchanged. For each available first card we sample 24 distinct complete tails, weighted by movable physical copies. Exact best response on this finite sampled prior; end-turn is legal and a terminal win it resolves counts. This is not enumeration of all 18-card permutations, opposing hands or future randomness."))


if __name__ == "__main__":
    run()
