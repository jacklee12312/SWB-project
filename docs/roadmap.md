# SWB Engine Roadmap

Last refreshed: 2026-08-19.

This document describes the current executable baseline, the active work
sequence, and known remaining risks. It is not an append-only development
history. Use Git history and saved reports for past milestones.

Executable code and tests remain the source of truth. Card counts come from
the current SQLite/database snapshot and must be refreshed when that snapshot
changes.

## Current Baseline

### Card Data And Rules

- The current database contains 826 definitions: 735 collectible cards and
  91 non-collectible/generated cards.
- `data/reports/rule_coverage.json` currently classifies all 735 collectible
  cards as `covered_exact`; all have mapped clause evidence and a per-card
  structured rule or audited declaration.
- `data/reports/token_audit.json` currently reports all 91 generated cards as
  entry/behavior complete with executable producer paths.
- The ability registry has 34 entries: 18 implemented, 5 partial, and
  11 placeholder. This registry is deliberately conservative: primitive
  support does not automatically promote a higher-level keyword.
- Exact coverage proves that imported text is mapped to structured behavior and
  named tests. It does **not** prove that every cross-card timing combination,
  mode boundary, or rare runtime path is bug-free.
- Card-specific behavior lives in `data/rules/`. Generic damage, summon,
  destroy, banish, transform, draw, return, modifier, targeting, mode, trigger,
  Faith, emblem, Fusion, Invocation, Activate, and Union Burst behavior belongs
  in the engine rather than card-ID branches.

### Deterministic Engine

- The engine owns all match randomness through a seeded RNG.
- Commands, events, effects, state-based checks, simultaneous death batches,
  pending choices, snapshot/restore/clone, and bounded trigger-loop diagnostics
  are implemented and tested.
- Illegal commands and illegal RL actions are required to be atomic and leave
  the state, RNG, queues, and fingerprints unchanged.
- Stable entity IDs are independent of presentation slots; zone ownership and
  entity uniqueness are enforced by invariants.
- Target candidate generation is shared by commands and the RL adapter.
  Selected, random, all, implicit, multi-target, stale-target, and
  source-leaving-play paths have direct coverage.
- Ordinary evolution, Super-Evolution, effect evolution, and the distinct
  “evolution” versus “this follower evolved” trigger scopes are implemented.
- Turn-boundary batching covers emblem/crest priority, board sources,
  Last Words, newly generated sources waiting for the next batch, lethal queue
  termination, and the reviewed Marwynn/Balt timing cases.
- Same-name emblems do not stack; Faith and emblems share the five-slot leader
  area.
- Known real regressions for conditional Storm on Zoe and Accelerate
  availability when the full-cost body is playable have focused tests.

### Tests And Verification

- The complete suite currently runs 2,687 tests successfully with one
  conditional skip.
- The mandatory compile check is:

```powershell
python -m compileall -q swb scripts tests
```

- The standard rules/RL smoke checks are:

```powershell
python -m scripts.random_self_play --games 100
python -m scripts.rl_mixed_match --output data/rl_mixed_match.log
```

- Broad shared-engine changes use at least 1,000 random self-play games.
- Test count alone is not a card-correctness metric. Runtime clause coverage
  and forced boundary scenarios are still needed.

### Fixed Decks And Training Scope

- The fixed-deck registry exposes eight valid 40-card decks across all seven
  playable classes:
  - Havencraft evolution deck
  - Forestcraft
  - Swordcraft
  - Runecraft
  - Dragoncraft
  - Abysscraft/Nightmare
  - Portalcraft Myuu
  - Portalcraft Lishenna
- These decks contain exactly 111 different collectible card IDs before adding
  recursively generated/reference cards.
- The specialist matchup scheduler keeps one learner deck fixed and cycles the
  ordered opponent pool through both player positions.
- Only transitions made by the specialist learner side enter its PPO update.
  The current specialist checkpoints therefore do not represent a universal
  policy for every deck.
- Deck manifests, source hashes, assignments, side balance, seeds, rule
  versions, and per-matchup results are saved in checkpoints and reports.

### RL Environment And Observations

- The action layout is `action-112-v2` with 112 fixed actions.
- The legacy v1 observation contains 304 floats.
- Observation v3.6 and v4.0 are frozen for checkpoint compatibility.
- New training defaults to Observation v4.1.
- V4.1 retains v4.0's audited information/privacy contract while using typed
  structured inputs: 15,757 non-card values, 1,290 shared card indices, and
  93 semantic Transformer tokens for the current vocabulary.
- The standard v4.1 policy keeps a 256-wide, four-layer Transformer and a
  512-wide GRU, with 5,581,698 parameters for the current 826-card vocabulary.
- Opponent hidden hand identities, unknown deck contents/order, raw entity IDs,
  and future randomness are excluded from policy observations.
- The online UI redacts private opponent state, while schema-v2 persisted match
  history retains the unredacted state and complete legal-action/policy data
  for offline review.
- Observation manifests, action manifests, card vocabulary, Catalog, RuleBook,
  coverage report, training pool, match setup, and seed derivation are
  versioned or hashed.

Relevant design documents:

- [`observation_v4_field_audit.md`](observation_v4_field_audit.md)
- [`observation_v4_1_design.md`](observation_v4_1_design.md)
- [`observation_v3_6_v4_1_learning_ablation.md`](observation_v3_6_v4_1_learning_ablation.md)
- [`rl_architecture_audit.md`](rl_architecture_audit.md)

### PPO And Training Performance

- Recurrent masked PPO, CPU/CUDA execution, atomic checkpoint/resume,
  fixed-seed evaluation, opponent snapshots, single-process collection,
  multi-process rollout, and central GPU inference are implemented.
- Multiprocess rollout workers keep only the rules engine. One learner-owned
  CUDA model dynamically batches inference requests while preserving separate
  recurrent state and policy RNG per episode.
- A policy generation remains frozen for one synchronous rollout collection;
  actor/learner policy lag has not been introduced.
- On the RTX 4080/i7-13700KF, the earlier v3 central-inference change improved
  a same-checkpoint profile from 153.39 to 193.28 agent steps/s (+26.0%).
- In the later matched three-seed experiment, v4.1 averaged 99.84 agent
  steps/s versus v3.6's 271.25. V4.1 is therefore currently about 2.72 times
  as expensive in wall-clock terms under that experiment.
- The v3.6/v4.1 strength comparison did not establish a winner:
  - against one frozen reference, v4.1 averaged 84.52% and v3.6 82.02%;
  - the seed-level difference interval crossed zero;
  - in 600 direct games v4.1 scored 49.33%.
- Keep v4.1's richer state contract for new work, but improve its end-to-end
  throughput before large scaling.

### Match Simulator

- The local simulator supports human-versus-policy matches, mulligan, legal
  plays, targeting, attacks, evolution, Super-Evolution, Extra PP, and fixed
  deck selection.
- The UI can select among allowlisted compatible checkpoints at new-match
  boundaries.
- Match records are persisted atomically with private state, public/redacted
  views, full legal-action sets, model logits/probabilities, values, structured
  engine events, and animation cues.
- Leader panels display deck/hand/graveyard counts, Faith/emblems, and class
  resources; hand cards display Union Burst/Super Skybound Art progress when
  defined.

### SWB Vision Boundary

- The local simulator service accepts `swb-vision-card-snapshot` v1 over a
  loopback-only HTTP endpoint and atomically persists the latest validated
  payload.
- Cross-frame-committed card IDs are resolved through the runtime Catalog;
  provisional, unknown, and Catalog-missing observations are never promoted.
- Vision ingestion is isolated from deterministic `GameState`. A machine-
  readable capability gate blocks policy use until scene, side, zone, runtime
  stats, resources, and real-client legal actions are available.
- The next coherent slice is calibrated self/opponent and hand/board zone
  assignment. Full Observation reconstruction and policy advice remain later
  slices rather than inferred defaults.

### Known-deck search boundary

- An offline PUCT/MCTS core can branch the deterministic environment and use a
  recurrent PPO policy/value evaluator on CPU or CUDA.
- Exact-deck determinization canonicalizes hidden cards before sampling, so
  results cannot depend on the live opponent hand/deck partition or true deck
  order; root public Observation and legal actions are checked after every
  sample.
- V1 deliberately blocks generated/fused private cards and deck-content
  mutations; unobservable per-copy progress is reset to printed state and
  audited.
- A v1 hand-belief pipeline now uses only sanitized v4.1 public history, the
  partition-invariant known-deck remainder, and public hand count as inputs.
  True hidden hands are training labels only. Validation is split by game and
  must beat uniform hypergeometric sampling on both Brier score and log loss
  before its weights are admitted to MCTS.
- Independent determinization trees can now be CPU-threaded, their leaves can
  share one batched GPU policy/value forward pass, and sampled worlds can be
  reused as search workspaces. The engine snapshot payload was reduced by
  excluding reconstructible bound callbacks; local same-budget tactical search
  improved by roughly 3.4x at 1x16 and 4.7x at 4x16.
- Server evidence now shows the remaining Python engine work is GIL-bound:
  requested tree threads exist, but each search process consumes only about one
  CPU core. Deterministic matchup sharding can therefore run formal MCTS
  evaluation in separate processes and merge disjoint fixtures. A short local
  CPU parity benchmark preserved all 18 game outcomes and improved wall time
  from 28.89 to 19.42 seconds with four processes; a clean server worker-count
  A/B remains required before setting a default.
- A persistent per-decision PPO-MCTS process pipeline is now implemented for
  evaluation. CPU workers retain engine workspaces across decisions and send
  compact encoded leaves to one central model process for batched inference.
  A local 4x64, ten-search parity benchmark was bit-for-bit identical at the
  reported root statistics, improved steady-state search time from 31.71 to
  9.73 seconds (3.26x), and remained 1.97x faster after including one-time
  Windows worker startup.
- Vector rollout can now use one asynchronous global MCTS service. Ordinary
  games keep advancing while searched decisions wait; roots sharing one model
  advance together even when their deck contracts differ, and leaves are
  merged into the same GPU call. Search can target a frozen opponent or the
  current learner. Learner search returns a soft root-visit target, excludes
  that transition from the PPO ratio loss, retains its critic target, and adds
  a configurable policy-distillation loss. A server six-root
  D4/S64 check raised the leaf batch from 16 to 96 and reduced isolated search
  time by 1.26x. One-lineage throughput improved by 24%, but six-lineage
  aggregate throughput regressed because each trainer still owns a separate
  service and CPU pool. The path remains opt-in; the next gate is a per-GPU
  service shared across lineage trainers. Learner-search throughput must be
  measured separately because a 25% shallow-search gate creates much denser
  request traffic than the historical 2% opponent experiment. That gate has
  now been measured: six D4/S8 lineages summed to 34.27 steps/s (30.68
  end-to-end), only 9.10% of eligible learner decisions produced targets after
  determinization fallback, and worker-message waiting consumed 87.44% of
  collection time. A worker-side eligibility preflight plus recoverable
  executor handling subsequently raised the identical configuration to 183.60
  steps/s (164.55 end-to-end), eliminated executor resets, lowered worker
  waiting to 30.36%, and raised target coverage to 15.36%. The practical scale
  gate now passes. A subsequent host scan selected six rollout plus two search
  workers with a 20 ms root-coalescing window. Caching one immutable template
  per episode and sending only later dynamic snapshots raised the same
  six-lineage D4/S8 configuration from 199.02 to 221.72 summed steps/s and cut
  repeated worker-to-central search payload bytes by 80.26%, with identical
  search attempts/completions and zero executor resets. Matching LRU caches on
  the parent and persistent tree processes then removed the complete template
  from 83.92% of tree commands. The strict same-search-count run improved from
  221.72 to 226.17 summed steps/s and from 172.24 to 177.73 end-to-end; a repeat
  reached 235.45 and 189.84 respectively, with zero executor resets. The next
  performance lever is cross-trainer per-GPU batching or a lighter search
  state; broader determinization coverage remains the correctness lever.
- The next correctness slice is a public belief ledger for generated/fused and
  deck-mutated states. The next performance gate is a cross-trainer per-GPU
  MCTS service with one CPU pool and frozen-model cache. Workstation settings
  are not assumed to transfer unchanged.

## Active Work Sequence

The authoritative execution plan is:

- [`card_bug_audit_and_training_speed_checklist.md`](card_bug_audit_and_training_speed_checklist.md)

The two stages are sequential. Formal long-running training must not begin
while P0/P1 card-rule defects remain open.

### Stage 1: Complete Card-Bug Audit

Audit progress:

- Checklist 1.0 is complete. `scripts/report_card_bug_audit.py` now owns the
  deterministic P0-P3 definitions, training-blocking policy, ledger schema,
  validation, and JSON/Markdown rendering. The saved empty baseline lives at
  `data/reports/card_bug_audit/bug_ledger.{json,md}` and is guarded by seven
  focused tests. An empty ledger does not pass either card-audit gate.
- Checklist 1.1 is complete. The deterministic baseline records Git, database,
  source, RuleBook, audit, Catalog, vocabulary, training-pool, and all eight
  deck hashes. The 111-card collectible union expands to a 147-card recursive
  reference/producer closure (116 collectible and 31 generated), and every
  entry resolves through the database plus the applicable exact/token audit.
  Eight focused tests guard producer parsing, stable IDs, hashes, and
  byte-identical regeneration.
- Checklist 1.2 is complete. The initial runtime matrix contains 147 stable card
  rows and 161 source-clause rows (143 main and 18 alternate-mode), validates
  69 referenced test files and 146 applicable source hashes, and keeps 1,224
  applicable runtime dimension rows explicitly `not_tested`. Structural exact
  coverage therefore does not pass the runtime gate.
- Checklist 1.3 is complete for the 147-card training closure. All 161
  Chinese/English/Japanese clauses and normalized printed fields match their
  preserved raw imports, all 76 references resolve to the named card version,
  and every applicable condition/timing/quantity/dedup source signal has a
  structured-rule marker. The external ruling queue is empty, with its evidence
  hierarchy and required URL/date/conclusion/summary contract frozen; this is
  only a source-alignment result, not a runtime-gate waiver.
- The complete suite now has 2,695 passing tests plus one conditional skip.
  The next unchecked item is checklist 1.4: generate the alternate-mode and
  cost-boundary matrix, compare commands/masks/execution, and preserve illegal
  action atomicity for the full 147-card training closure before catalog
  expansion.

#### 1. Freeze The Audit Baseline

- Record the Git commit, database/source hash, card counts, RuleBook, Clause,
  Token, Ability, Catalog, vocabulary, and training-pool hashes.
- Record all eight deck manifests and compute the exact 111-card collectible
  union plus its recursive generated/reference closure.
- Produce deterministic machine-readable baseline and closure reports.

#### 2. Build Per-Card, Per-Clause Audit State

- Replace the single “exact” conclusion with dimensions for source mapping,
  normal behavior, thresholds, alternate modes, entry methods, targets,
  timing, capacity, randomness, action-mask parity, runtime execution, and
  official/client evidence.
- Distinguish passed, failed, untested, not applicable, and ruling-uncertain.
- Invalidate stale evidence automatically when imported source text changes.

#### 3. Run High-Risk Mechanic Matrices

Prioritize the two families that already produced real defects:

1. Alternate modes and cost boundaries:
   Accelerate, Crystallize, Enhance, Mode, Invocation, current-cost changes,
   remaining PP, no-target paths, and board/hand capacity.
2. Keyword provenance and entry methods:
   play, summon, deck summon, reanimate, copy, transform, ordinary evolution,
   Super-Evolution, effect evolution, and conditional Storm/Rush/Ward states.

Then cover:

- targets, pending choices, stale targets, source departure, and duplicate
  multi-target policy;
- trigger timing, turn-boundary priority, simultaneous deaths, Last Words, and
  lethal queue termination;
- zones, hand/board caps, deck-out, emblems/Faith, and class resources;
- combat, damage replacement, Super-Evolution protection, game end, and RNG;
- command/action-mask agreement, Observation privacy, and replay determinism.

#### 4. Add Runtime Clause Coverage And Reproduction

- Record clause-level execution without parsing Chinese logs.
- Distinguish “never reached” from “reached and passed.”
- Generate forced boundary states for clauses not reached in ordinary play.
- Save portable reproduction bundles with hashes, decks, seed, snapshot,
  command, mask, events, expected result, and actual result.
- Minimize each confirmed defect and retain it as a permanent real-card or
  generic-mechanic regression test.

#### 5. Pass The Gates

Eight-deck gate:

- all 111 collectible cards and recursive generated/reference cards audited;
- all applicable mode, keyword, target, timing, resource, and capacity paths
  tested;
- no open P0/P1 defect;
- no runtime unsupported/placeholder event in the audited closure;
- zero illegal mutation or mask mismatch;
- at least 1,000 reproducible games plus forced scenarios.

Full-catalog gate:

- all 735 collectible and 91 generated cards represented in the clause matrix;
- every applicable mechanism matrix completed;
- uncertain rules resolved or excluded explicitly from the training Catalog;
- no open P0/P1 defect;
- remaining P2/P3 issues documented with reproductions and impact;
- at least 10,000 stratified games plus forced scenarios;
- final audit report and frozen rule baseline produced.

Passing the eight-deck gate may allow exploratory profiling. Formal Stage 2
optimization baselines and strength training wait for the full-catalog rule
baseline.

### Stage 2: Training-Speed Optimization

#### 1. Establish A Fair Baseline

- Use the frozen Stage 1 rule commit and one compatible v4.1 checkpoint.
- Fix hardware, software, deck schedule, seed, workers, threads, rollout,
  sequence length, minibatch, epochs, and power/background conditions.
- Exclude warm-up and run at least three independent 100,000-step profiles.
- Save median/P95 throughput, CPU/GPU/RAM/paging, batch size, and stage timing.

#### 2. Explain The Wall Time

Instrument mutually exclusive costs for:

- worker engine resolution, legal actions/mask, Observation, reset, IPC send,
  and inference wait;
- central request queueing, batch formation, CPU packing, H2D, model forward,
  distribution sampling, D2H, and dispatch;
- learner tensor construction, H2D, forward/loss, backward, clipping, and
  optimizer step.

The measured stages should explain at least 90% of wall time before selecting
an optimization.

#### 3. Optimize Without Changing PPO Semantics

Priority A-class candidates:

- central batch-wait, stable worker-count, and worker-thread sweeps;
- preallocated/contiguous observation and IPC buffers;
- fewer Python/NumPy/Tensor copies and correct compact dtypes;
- pinned memory/non-blocking H2D where measurements support them;
- v4.1 static-card preprocessing and token-packing hot paths;
- equivalent attention/kernels, projection fusion, and safe fixed-batch
  bucketing/CUDA Graphs;
- learner buffer reuse and moving invariant work out of minibatch loops.

Each change must be independently attributable and preserve trajectory,
log-probability, value, hidden-state, checkpoint, and policy-generation
contracts.

#### 4. Evaluate Numerical Or Algorithmic Changes Separately

- FP16/BF16/TF32, `torch.compile`, and fused optimizers require numerical
  stability and small learning-effectiveness tests.
- Rollout length, epochs, minibatches, Observation reduction, model resizing,
  and actor/learner asynchrony change training semantics and require separate
  three-seed experiments.
- Do not introduce policy lag until synchronous optimizations are exhausted and
  PPO ratio/clip behavior is explicitly revalidated.

#### 5. Speed Gate

- At least one end-to-end A-class optimization adopted.
- Three-run median throughput improves by at least 25% over the new frozen
  baseline, or measurements identify the hard bottleneck and justify the next
  route.
- At least 100,000 steps run without OOM, paging failure, deadlock, worker
  leakage, increased abnormal truncation, illegal action, or mask mismatch.
- Final report records accepted, rejected, and inconclusive candidates.

## Known Risks And Limitations

### Rules Correctness

- All 735 collectible cards are structurally exact, but cross-card corner cases
  have not yet passed the new runtime clause matrix and full-catalog gate.
- Existing tests are strong on direct behavior but uneven as a proof that every
  alternate mode, entry method, timing combination, and capacity boundary has
  executed.
- Official rulings remain necessary when text does not uniquely specify
  priority, target availability, snapshots, or simultaneous outcomes.
- `repeat` intentionally rejects nested manual `requires_target`.
- Random hand, graveyard, and mixed follower/leader multi-target operations
  remain deliberately limited until a verified card requires broader schema.
- `death_batch_start` emblem triggers remain unsupported until a real rule
  establishes their ordering semantics.
- Source-backed continuous derived modifiers need a separate generic lifecycle
  primitive when a verified card requires them.
- Future cards or database refreshes invalidate the current exact/audit gate
  until their text, references, tokens, rulings, rules, and tests are refreshed.

### Training And Evaluation

- V4.1 is richer but materially slower than v3.6 in the matched experiment.
- The current Havencraft specialist learns only learner-side Havencraft
  transitions; choosing another deck in the simulator does not make the model
  proficient with that deck.
- The historical 1.2M-step specialist showed strong improvement over its early
  checkpoint, but it was trained across rules that were later corrected.
  Preserve it as historical evidence, not the definitive post-audit baseline.
- The Portalcraft Myuu matchup produced many max-step truncations in the
  historical specialist run. This needs a post-audit minimal reproduction and
  distribution analysis before interpreting that matchup's training results.
- Random-legal and initialization opponents are saturated floors, not adequate
  promotion tests for strong policies.
- No experiment yet demonstrates a universal policy that can immediately play
  arbitrary unseen decks well.
- A distributed learner, adaptive curriculum, and asynchronous actor/learner
  pipeline are not implemented.

### Search

- Snapshot/restore/clone is correct and deterministic, but its payload and clone
  cost have not been optimized for high-branching tactical search.
- Known-deck information-set PUCT is implemented, but generated/fused hidden
  cards, deck mutations, a production cross-process cross-trainer search
  broker, and a production tactical search layer remain incomplete. The
  same-process cross-seed prototype routes models correctly but failed its
  throughput gate and remains opt-in. Structural preflight prevents expected
  blockers from serializing snapshots or restarting the persistent CPU pool;
  episode-scoped compact snapshots remove repeated static worker-to-central
  payloads, and matching parent/tree LRU caches remove repeated complete
  templates from the inner search command path.

## Deferred Work After The Two Active Stages

1. Train and evaluate a post-audit Havencraft specialist at meaningful scale.
2. Expand to a policy trained on both sides and multiple fixed decks.
3. Build a balanced cross-deck evaluation matrix and stronger opponent league.
4. Add curriculum or population-based opponent selection only after reliable
   held-out evaluation exists.
5. Decide whether one universal policy, deck-conditioned specialists, or a
   shared trunk plus specialist heads gives the best capacity/throughput trade.
6. Optimize snapshot/clone and add bounded tactical search if policy-only play
   still misses short forced lines.
7. Add future card snapshots through the frozen Catalog/Clause/Token/Ability
   gate.

## Working And Verification Policy

For every implementation slice:

1. Inspect relevant code/tests and `git status`.
2. Preserve unrelated user changes.
3. Make one coherent vertical change.
4. Add focused normal and edge-case tests.
5. Run the complete unit suite and compile check.
6. Run deterministic smoke tests appropriate to the changed boundary.
7. Update this roadmap and the active checklist only for verified facts.
8. Report files, commands, results, generated reports, limitations, and the
   next unchecked task.

Required commands:

```powershell
python -m unittest discover -s tests -v
python -m compileall -q swb scripts tests
```

For legal-action, resolution, card, target, combat, turn, or Observation
changes:

```powershell
python -m scripts.random_self_play --games 100
python -m scripts.rl_mixed_match --output data/rl_mixed_match.log
```

Use 1,000 self-play games for broad shared-engine changes. Use the larger
1,000/10,000-game gates and three-run performance measurements only where the
active checklist requires them.
