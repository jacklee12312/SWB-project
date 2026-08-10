# Heuristic evaluation anchor v1

`heuristic_v1` is a deterministic rules-based opponent for measuring PPO
checkpoints against one stable, human-readable reference. It is an evaluation
anchor, not a claim of expert play and not a default PFSP/League opponent.

The policy uses only public engine state and executable legal commands. It
does not inspect hidden cards, branch on card IDs, clone the game, search future
states, or modify the environment while choosing an action. Equal scores are
resolved by the stable RL action ID, so a fixed state always produces the same
choice.

V1 implements these generic preferences:

- replace opening cards above three cost;
- take immediate lethal attacks before other actions;
- prefer favorable follower trades over ordinary face damage;
- evolve an attack-ready follower when the stat increase creates lethal or a
  valuable trade;
- play affordable cards before ending the turn;
- preserve Extra PP during the first three maximum-PP turns unless it unlocks
  lethal or the leader is under immediate lethal pressure;
- use Extra PP from four maximum PP onward when it unlocks a legal payment;
- avoid starting fusion because V1 cannot yet value the resulting future
  state, while still resolving an already-pending fusion choice safely.

Known limitations are intentional and visible: V1 has no multi-action lethal
search, spell-effect valuation, class-specific resource plan, deck archetype
plan, opponent-range inference, or long-horizon resource model. Targeted effect
choices use a generic entity-value estimate and can therefore be wrong for
beneficial friendly effects. Those gaps should become new explicitly versioned
anchors rather than silently changing `heuristic-v1`.

Run a mirrored evaluation with:

```powershell
python -m scripts.evaluate_ppo data/checkpoints/ppo_smoke.pt --opponent heuristic_v1 --seed-count 98 --max-agent-steps 512
```

The output configuration records `heuristic_policy_version` so reports can be
compared without confusing different rule-bot revisions.
