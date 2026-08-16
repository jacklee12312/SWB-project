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
alone as a complete Observation. The next vertical slice should add calibrated
side/zone assignment while retaining the same card snapshot transport and
Catalog validation.
