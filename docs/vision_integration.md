# SWB Vision integration v1

The first integration boundary accepts card-level snapshots from the separate
`SWB vision` repository. It is deliberately narrower than an engine
`GameState`: current Vision output can identify and stabilize visible card art,
but it does not yet recover every field needed by Observation v4.1 or the
112-action mask.

## Local endpoints

`scripts.run_match_simulator` owns the local-only receiver:

- `POST /api/vision/snapshot` validates one `swb-vision-card-snapshot` v1;
- `GET /api/vision/state` returns the latest validated snapshot, Catalog
  mapping, and policy capability gate.

The latest validated payload is written atomically to the ignored
`data/vision_bridge/latest.json`. Invalid payloads return HTTP 400 and do not
replace the last valid state.

Start the receiver without the simulator frontend when only the Vision bridge
is needed:

```powershell
python -m scripts.run_match_simulator --no-frontend --no-browser
```

The Vision monitor publishes to the receiver's default endpoint:

```powershell
cd "E:\SWB vision"
.\.venv\Scripts\swb-vision.exe pipeline monitor-region
```

## Trust boundary

The receiver resolves every committed, matched `canonical_card_id` through the
immutable runtime Catalog. Unknown IDs are reported as `catalog_misses` and are
never promoted. Unknown and provisional card observations remain visible in
counts but are not mapped as accepted cards.

Ingestion never mutates `GameState`. `policy_bridge.ready` stays false until
the producer explicitly supplies all required capabilities:

- scene stability;
- self/opponent side;
- hand/board/leader-area zone;
- runtime card stats and attributes;
- leader and class resources;
- the real client's legal action set.

This gate prevents the simulator or PPO policy from treating card identity
alone as a complete Observation.

## Timeline candidate validation

`swb.integration.vision_timeline` provides the next read-only boundary for
offline recording work. Given one explicit `GameEngine` checkpoint, the
`side -> player_index` mapping, and one SWB Vision timeline transition, it:

- clones the engine checkpoint and enumerates `legal_commands()`;
- intersects `play_card`, `evolve`, and `super_evolve` commands with the
  Resolver card hypotheses;
- applies each matching command only on another clone;
- compares the projected health, PP, EP/SEP and zone counts with the visible
  state deltas;
- marks a sample training-eligible only for one unique legal command with fully
  consistent comparable deltas.

Multiple copies, multiple play modes, unknown card identity, wrong active side,
or a state-delta mismatch remain explicit blockers. The caller's engine is
never advanced.

This is not yet an automatic recording replay. A real recording still needs a
trusted initial engine checkpoint (including both deck lists and hidden state),
track-to-entity binding, targets/choices, and a unique command sequence between
checkpoints. Until those are present, timeline candidates must not be promoted
to human-game training data.
