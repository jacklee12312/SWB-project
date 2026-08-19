# Known-deck MCTS v1

This first search slice is an offline, leakage-guarded experiment. It does not
replace PPO training and it is not a complete AlphaZero or imperfect-
information solver.

## Information contract

The searching player may use both exact starting deck lists and every field in
their normal public Observation. Their own visible hand is preserved. Before
each independent search tree, the sampler:

1. canonicalizes and reshuffles the searching player's unknown future deck;
2. canonicalizes the opponent's remaining deck plus hidden hand;
3. resamples the opponent hand allocation while preserving its public count;
4. independently reseeds future game randomness;
5. verifies that the root action mask and public Observation did not change.

Canonicalization before shuffling ensures the sample is independent of the
live engine's true hidden hand/deck partition and true deck order. V1 rejects
generated or transformed hidden cards, fusion state, and deck-content
mutations. Private spellboost, in-hand progress, buffs, granted abilities, and
per-copy deck modifiers are reset to printed state and counted in the audit;
copying their live values would leak information, while modelling their belief
distribution is a later slice.

## Search contract

Each sampled world gets an independent PUCT tree. Engine transitions and tree
bookkeeping run on CPU; the recurrent PPO policy/value evaluator runs on its
configured Torch device and can therefore use CUDA. Values are converted to
the original root player's perspective, including minimizing opponent nodes.
Every legal child is visited once before PUCT can reuse a branch. At the root,
25% of the prior is uniform by default (and recorded in the report), preventing
a confidently wrong PPO prior from making a small search identical to the raw
policy. Root visit counts, values, and priors are aggregated across worlds.

The optimized execution path can now advance independent determinization trees
with CPU worker threads and collect their leaves into one GPU policy/value
forward pass. Within one tree, optional virtual visits allow a small leaf batch
without repeatedly selecting the same branch. Sampled worlds can be reused as
the first search workspace; additional workspaces are cloned once and restored
for later simulations. The legacy serial path remains the default so existing
experiments do not silently change search semantics.

The engine snapshot boundary also excludes two reconstructible bound callbacks
that previously serialized the engine recursively. On the local RTX 4080
workstation benchmark, the snapshot payload fell from 1,234,881 bytes to 42,314
bytes, snapshot creation rose from 116.47/s to 2,772.03/s, and environment clone
rose from 32.41/s to 723.89/s. With the same 20M checkpoint, tactical case, and
search budget, 1 determinization x 16 simulations fell from about 0.70 seconds
to 0.20-0.21 seconds. Four determinizations x 16 simulations fell from about
3.17 seconds to 0.66-0.68 seconds when their leaves were evaluated together.
Four CPU tree threads did not improve this workstation result, so the measured
local recommendation is `tree_workers=1`; the switch remains available for a
separate server A/B.

Large virtual leaf batches are not automatically better. At only 16 simulations
a batch of eight changed the chosen action and was slower because the tree had
too few completed results to guide the next selection wave. Use batch two for
one small tree, or batch one across four determinizations (an effective GPU
batch of four), until larger-budget quality tests justify a wider batch.

### Process-level evaluation sharding

Server measurements showed that `ThreadPoolExecutor` does not make the Python
rules-engine portion of independent trees use multiple CPU cores. Each search
process created the requested worker threads but remained at approximately one
fully occupied CPU core while the GPU waited for leaves. Environment restore,
tree traversal, legal-action generation, and command resolution remain
dominated by Python bytecode and therefore by the CPython GIL.

Formal evaluation can now shard the deterministic class-matchup sequence across
independent Python processes with `scripts.run_parallel_mcts_evaluation`. Each
process owns its model, engine, RNG stream, and disjoint matchup cells, so this
raises aggregate throughput without changing one game's search or sharing
private state. A local CPU smoke benchmark covering 18 mirrored games produced
identical game outcomes and fixture seeds: four processes reduced wall time
from 28.89 seconds to 19.42 seconds (1.49x). This short run includes four model
loads and is an implementation check rather than the final server throughput
claim.

The process-level runner does not reduce the latency of one MCTS decision.
The first implementation of that next layer is now available through
`PersistentPPOKnownDeckMCTSExecutor` and
`--opponent-search-process-workers`. Each child process owns reusable engine
workspaces and tree state. It sends only flattened observations, card indices,
legal masks, and recurrent hidden rows to the model process; the model process
concatenates all ready leaves into one PPO forward pass and returns dense policy,
value, and next-hidden results. Full environments are not copied over IPC for
each leaf, and no worker owns a CUDA model.

On the local RTX 4080, ten identical-size 4-determinization x 64-simulation
searches with leaf batches of four remained exactly identical to the local
batched implementation. Persistent search time fell from 31.71 to 9.73 seconds
(3.26x). Starting four Windows spawn workers cost 6.39 seconds once; including
that startup, ten searches were 1.97x faster. The first search created 16
engine workspaces and the following nine created none. A real match normally
contains enough searched decisions to amortize startup, but the server still
needs a clean worker-count A/B before this becomes the default.

The first server adaptation used one B-30M checkpoint on an RTX 4090 48GB.
Five 4-determinization x 64-simulation searches remained bit-for-bit identical
to the local batched path. Persistent search fell from 15.37 to 5.50 seconds
(2.80x); four Linux spawn workers cost 4.03 seconds once. A 4,096-step PPO
resume smoke then completed at 49.45 agent steps/s with 24 successful searched
decisions and 6,144 simulations. This was close to the earlier 1x16 sparse-MCTS
run's 51.38 steps/s despite performing sixteen times as many simulations per
successful decision.

The outer matchup sharder and inner tree processes multiply. For example,
four matchup shards with four search workers create sixteen CPU workers. Size
both levels against available physical cores rather than enabling both at their
maximum. Moving more engine hot paths to code that releases the GIL remains a
separate option.

The same process-worker option is wired into single-worker PPO training as
`--opponent-search-process-workers`. It is deliberately off by default. It is
useful only for multi-determinization search. CPU workers now remain alive
across training episodes; when the class/deck matchup or frozen opponent model
changes, the parent replaces the compact engine template and central evaluator
without respawning the processes. This makes sparse search practical while
preserving per-episode hidden-state and determinization boundaries. Use the
benchmark and a short training A/B before enabling it for a long run.

### Shared vector-rollout search service

The guarded training path is no longer limited to one rollout worker. When
`rollout_workers > 1`, frozen-opponent search requests can be sent to one
asynchronous `GlobalPPOKnownDeckMCTSService`. Rollout workers whose games do
not need search continue advancing normally. Compatible requests (the same
frozen policy and engine/deck contract) are coalesced; CPU processes advance
all of their trees together, and every ready leaf is concatenated into one GPU
policy/value call. A lock serializes those calls with ordinary central PPO
inference so two host threads never mutate/use one model concurrently.

This path remains off by default and requires
`--opponent-search-process-workers` when vector rollout is enabled. Search is
still restricted to the non-trainable frozen-opponent side, so learner actions
and PPO old log probabilities remain on-policy. The worker serializes an engine
template only for decisions actually selected by the sparse-search gate; this
is correct and adequate for the first integration, but a compact per-episode
template cache is a remaining IPC optimization.

A local RTX 4080 two-root smoke used one determinization, two simulations,
depth two, leaf batch one, and two CPU processes. The shared batch preserved
the selected actions and root statistics within GPU numerical tolerance,
raised the maximum leaf batch from one to two, reduced shared IPC rounds from
four to two, and took 0.0357 seconds versus 0.0586 seconds for two sequential
process searches (1.64x). Windows process startup still cost about 3.20 seconds
and must be amortized by a real training run. The report is saved at
`data/reports/mcts_global_service_local_smoke.json`.

The server 30M-to-40M experiment uses six B-30M lineages, the same frozen PFSP
manifests as the existing ordinary B-40M control, and changes only sparse MCTS:
2% of eligible frozen-opponent decisions use four determinizations, 64
simulations per determinization, depth eight, 25% root-uniform prior mixing,
leaf batches of four, and four persistent CPU processes. All six jobs run
concurrently (three per GPU), save every 1M steps, and have no quality gate.

## Sparse PPO experiment

The first training experiment does not put search inside the trainable PPO
actor. It continues six B-30M lineages for 10M steps and lets search control
only 2% of eligible decisions made by frozen opponents. Each selected decision
uses one determinization, 16 simulations, depth 8, and a uniform root prior.
Unsupported hidden states fall back to the original frozen policy. This keeps
the learner's sampled actions and old log-probabilities on-policy while testing
whether a slightly more tactical opponent produces a stronger learner. The
existing B-40M continuation is the control; this experiment is not evidence of
an improvement until both populations receive the same frozen evaluation.

## Public hand-belief pipeline

`scripts.generate_hand_belief_dataset` records v4.1 public observations,
including its sanitized public event history, together with the known-deck
hand-plus-deck multiset and public opponent hand count. Raw action IDs are not
stored because hand positions and mulligan choices can be private. The live
opponent hand is used only as a supervised label and is never part of model
input. States with generated hidden cards, fusion, or deck-content mutations
remain explicit v1 blockers.

`scripts.train_hand_belief` splits by whole game rather than adjacent states,
trains marginal card-presence probabilities, and compares held-out Brier score
and log loss against exact uniform hypergeometric sampling. A checkpoint is
admitted to search only if both metrics improve. An admitted checkpoint can be
passed to the tactical CLI with `--hand-belief-checkpoint`; MCTS then samples
hidden hands without replacement using the learned probabilities as weights.

```powershell
python -m scripts.generate_hand_belief_dataset `
  --games 10000 `
  --policy-checkpoint data/checkpoints/example/final.pt `
  --device cuda `
  --output data/hand_belief/self_play_v1.npz

python -m scripts.train_hand_belief `
  --dataset data/hand_belief/self_play_v1.npz `
  --output data/hand_belief/hand_belief_v1.pt `
  --device cuda
```

## Tactical CLI

Run a small search before increasing its budget:

```powershell
python -m scripts.search_tactical_case `
  --case data/tactical_scenarios/TACT-SE-0001-empty-board-storm.json `
  --checkpoint data/checkpoints/ppo_league_scale_20m/generation_021/seed_20260903/final.pt `
  --device cuda `
  --hand-belief-checkpoint data/hand_belief/hand_belief_v1.pt `
  --determinizations 4 `
  --simulations 32 `
  --leaf-batch-size 1 `
  --tree-workers 1 `
  --reuse-determinized-environment `
  --output data/reports/known_deck_mcts/tact-se-0001.json
```

The same execution controls are available to sparse frozen-opponent PPO search
as `--opponent-search-leaf-batch-size`,
`--opponent-search-tree-workers`, and
`--opponent-search-reuse-determinized-environment`. A 2,048-step local resume
smoke completed 17 optimized 4x16 searches (1,088 simulations total) without a
search failure; unsupported private states still followed the documented
fallback path.

The replay updates recurrent history only for the evaluated player. Feeding
the opponent's real private observations into its recurrent state would leak
the true hand even if the engine state were subsequently shuffled.

For aggregate evaluation throughput, for example:

```powershell
python -m scripts.run_parallel_mcts_evaluation checkpoint.pt `
  --device cuda `
  --cuda-devices 0 1 `
  --workers 8 `
  --classes 1 2 3 4 5 6 7 `
  --full-matchup-matrix `
  --determinizations 1 `
  --simulations 64 `
  --output data/reports/known_deck_mcts/parallel_eval.json
```

To test the persistent per-decision pipeline on one evaluation process:

```powershell
python -m scripts.evaluate_ppo checkpoint.pt `
  --device cuda `
  --opponent mcts_current `
  --opponent-search-determinizations 4 `
  --opponent-search-simulations 64 `
  --opponent-search-leaf-batch-size 4 `
  --opponent-search-tree-workers 1 `
  --opponent-search-process-workers 4 `
  --output data/reports/known_deck_mcts/process_eval.json
```

The reproducible local A/B entry point is
`scripts.benchmark_mcts_process_pipeline`.

For vector training, add both `--rollout-workers N` and
`--opponent-search-process-workers M`; searched roots using the same frozen
model are then batched automatically. Their deck lists may differ: each root
carries its own immutable engine template, while CPU workers keep a bounded
compatibility-keyed workspace cache. `--opponent-search-batch-wait-ms`
controls the short coalescing window (2 ms by default).

## 2026-08-19 server throughput gate

The heterogeneous-root implementation was checked on the two-GPU server with
the real sparse-search configuration: 2% of eligible frozen-opponent
decisions, four determinizations, 64 simulations, depth eight, and four-leaf
waves.

- A six-root isolated search reduced persistent-process wall time from 6.50 to
  5.17 seconds (1.26x), raised the maximum PPO leaf batch from 16 to 96, and
  reduced IPC rounds from 102 to 17 with identical reported root results.
- One lineage using 18 rollout workers improved measured end-to-end throughput
  from 49.8 to 61.75 agent steps/s. Its steady-state median was 70.21 steps/s,
  but this layout cannot be multiplied across all six lineages on the 48-core
  host.
- The existing six-lineage layout remains the aggregate-throughput winner at
  about 269.03 steps/s. Six-lineage global-service trials reached 198.31
  steps/s with four rollout/four search workers, 165.35 with two/four, and
  183.91 with two/two. At 2% search probability they averaged only 1.00--1.10
  roots per service batch, so the added per-trainer processes cost more than
  leaf fusion saved.

Therefore the per-trainer global service remains opt-in and is not the server
default. The next performance slice is one MCTS service and frozen-model cache
per GPU shared by the three lineage trainers on that GPU. This is the level at
which requests can be pooled without multiplying CPU search pools.
