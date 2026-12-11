"""Bounded within-turn search on independently sampled, viewer-visible reconstructions."""
from dataclasses import dataclass
import hashlib
import json
import numpy as np

# Scaling for the linear reranker, including terminal results. All material is
# evaluated from the same root player's public perspective in every world.
INITIAL_WEIGHTS = np.array([6., 1.2, 1.6, .8, .35, .35, .15], dtype=np.float32)
ZERO = np.zeros_like(INITIAL_WEIGHTS)

@dataclass
class Plan:
    actions: tuple
    expected: tuple
    features: np.ndarray
    reason: str

@dataclass
class Node:
    games: tuple
    plan: Plan
    signatures: tuple
    score: float
    guard: bytes | None = None

def observe(g, seat=None):
    return np.frombuffer(g.observation_v4(g.decision_player if seat is None else seat), np.uint8)

def legal(g):
    return tuple(g.legal_actions())

def signature(obs, mask, prior=None):
    descriptors = obs[1808:2704].reshape(112, 8)
    # Viewer-relative resources, current cards, statuses, pending kind, and
    # legal command semantics. Do not compare engine entity IDs or secret RNG.
    h = hashlib.blake2b(digest_size=16)
    changed = obs if prior is None else np.bitwise_xor(obs,prior)
    for part in (changed[:224], changed[816:896], changed[976:984], bytes(mask), descriptors[list(mask)]):
        h.update(part)
    return h.digest()

def fallback(actions, why):
    return [Plan((a,), (), ZERO, why) for a in actions]

def public_worlds(core, public_spec, number):
    spec = json.loads(public_spec)
    # The simulator only receives the same public projection for every hypothetical
    # world. Seeds are hashes of disclosed inputs, independent of the match seed.
    salt = hashlib.blake2b(public_spec.encode(), digest_size=8).digest()
    worlds = []
    for k in range(number):
        spec["seed"] = int.from_bytes(hashlib.blake2b(salt + bytes([k]), digest_size=8).digest(), "little")
        g = core.live_position(json.dumps(spec, separators=(",", ":")))
        g.set_pov_recording(True)
        worlds.append(g)
    return tuple(worlds)

def value_features(g, o):
    own = o[104:164].reshape(5,12).astype(np.int16)
    opp = o[164:224].reshape(5,12).astype(np.int16)
    units_me = (own[:,0] != 0) | (own[:,1] != 0)
    units_op = (opp[:,0] != 0) | (opp[:,1] != 0)
    # Amulets contribute board occupancy, but never follower attack.
    def fighting_power(board):
        units = board[board[:,10] == 0]
        return units[:,2].sum(), units[:,3].sum()
    ma, mh = fighting_power(own)
    oa, oh = fighting_power(opp)
    won = 0 if not g.terminated or g.winner not in (0,1) else (1 if g.winner == 0 else -1)
    return np.array([won, (int(o[4])-int(o[5]))/14, (ma-oa)/15, (mh-oh)/15,
                     (int(o[15])-int(o[16]))/5, (units_me.sum()-units_op.sum())/4,
                     (int(o[9])+int(o[10])-int(o[11])-int(o[12]))/3], np.float32)

def generate(core, game, obs, actions, stats, width=3, depth=6, cap=40, keep=7, worlds=2, finish_pruned=True):
    if len(actions) == 1 or obs[1] != 1 or not obs[2]:
        why = "forced" if len(actions)==1 else "pending_or_response"
        stats[why] += 1
        return fallback(actions, why)
    visible = core.live_view(game, game.decision_player, 0, include_redraw_counts=True)
    games = public_worlds(core, visible, worlds)
    roots = [legal(g) for g in games]
    if any(m != actions for m in roots):
        stats["projection_mask"] += 1
        return fallback(actions, "projection_mask")
    root_obs = [observe(g,0) for g in games]
    def descriptions(x):
        return x[1808:2704].reshape(112,8)[list(actions)]
    if any(not np.array_equal(descriptions(obs), descriptions(x)) for x in root_obs):
        stats["projection_semantics"] += 1
        return fallback(actions, "projection_semantics")
    baseline = np.mean([value_features(g,o) for g,o in zip(games,root_obs)], axis=0)
    def node(gs, path, expected, previous):
        observations = [observe(g,0) for g in gs]
        features = np.mean([value_features(g,o) for g,o in zip(gs,observations)], axis=0) - baseline
        score = float(INITIAL_WEIGHTS @ features)
        marks = tuple(None if g.terminated or g.truncated or g.turn != games[0].turn or g.decision_player != 0
                      else signature(o,legal(g)) for g,o in zip(gs,observations))
        reason = ("terminal" if all(g.terminated for g in gs) else "passed") if all(s is None for s in marks) else ""
        if not reason and len(set(marks)) > 1:
            reason = "public_chance"
        plan = Plan(path, expected, features, reason)
        guard = None if marks[0] is None else signature(observations[0],legal(gs[0]),previous)
        return Node(gs,plan,marks,score,guard)
    frontier = [Node(games, Plan((), (), ZERO, ""), (), 0.)]
    leaves = []
    expansions = 0
    clipped = False
    # All legal root actions receive a candidate even in a wide choice node.
    budget = max(cap,len(actions))
    for level in range(depth):
        children = []
        for n in frontier:
            moves = actions if not n.plan.actions else legal(n.games[0])
            for act in moves:
                if expansions >= budget:
                    clipped = True
                    break
                gs = tuple(g.clone_game() for g in n.games)
                for g in gs:
                    g.step(act)
                expected = n.plan.expected + ((n.guard,) if n.plan.actions else ())
                child = node(gs,n.plan.actions+(act,),expected,observe(n.games[0],0))
                expansions += 1
                # A sampled draw changes the information available to the actor.
                # End the current plan even when independent draws happen to match.
                if not child.plan.reason and any(observe(g,0)[13] < observe(parent,0)[13] for g,parent in zip(gs,n.games)):
                    child.plan.reason = "reveal"
                (leaves if child.plan.reason else children).append(child)
            if expansions >= budget:
                break
        if not children:
            break
        children.sort(key=lambda item:(-item.score,item.plan.actions))
        if level+1 == depth or expansions >= budget:
            for item in children:
                item.plan.reason = "budget"
            leaves.extend(children)
            clipped = True
            break
        # Preserve pruned prefixes as receding-horizon choices; never fill an
        # unsearched tail using true game state or a privileged rollout.
        for item in children[width:]:
            item.plan.reason = "beam"
        leaves.extend(children[width:])
        clipped |= len(children)>width
        frontier = children[:width]
    # For pruned deterministic prefixes, evaluate the legal sequence ending
    # with End Turn. An unresolved choice or reveal still requires replanning.
    completions = 0
    for i,item in enumerate(leaves):
        if finish_pruned and item.plan.reason in ("budget","beam") and all(0 in legal(g) for g in item.games):
            gs = tuple(g.clone_game() for g in item.games)
            for g in gs:
                g.step(0)
            leaves[i] = node(gs,item.plan.actions+(0,),item.plan.expected+(item.guard,),observe(item.games[0],0))
            completions += 1
    leaves.sort(key=lambda item:(-item.score, item.plan.reason in {"budget","beam"}, -len(item.plan.actions),item.plan.actions))
    # When a complete line exists for a given first action, prefer it over a
    # partial line of equal score. Distinct action orders remain separate choices.
    selected = []
    seen = set()
    for item in leaves:
        key = item.plan.actions[0]
        if key not in seen:
            selected.append(item.plan)
            seen.add(key)
        if len(selected) >= keep:
            break
    for item in leaves:
        if len(selected)>=keep: break
        if all(p.actions!=item.plan.actions for p in selected):
            selected.append(item.plan)
    assert selected
    stats.update(searches=1, expansions=expansions, end_completions=completions, simulated_steps=(expansions+completions)*worlds,
                 unpruned_search=int(not clipped), candidate_plans=len(selected),
                 offered_multistep=sum(len(p.actions)>1 for p in selected))
    return selected
