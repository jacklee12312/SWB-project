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
`--opponent-search-process-workers` when vector rollout is enabled. The legacy
option name now controls the shared PUCT execution pool for both frozen-
opponent and learner searches. The first eligible searched decision in each
episode serializes one complete engine template. Later searched decisions from
that episode send only `EnvironmentSnapshot`; the central collector restores
those snapshots into an episode-scoped template and drops it when the episode
ends. This keeps static rules, card data, and deck assets out of repeated IPC
without sharing mutable state across episodes.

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

## Learner PUCT distillation

`--learner-search-probability` moves search onto decisions owned by the
trainable policy. PUCT uses the current network policy as its prior and the
current value head for leaves. Known-deck determinization continues to sample
private opponent zones from the public information set; the true hidden hand
is never supplied to the evaluator. Search returns the complete root visit
distribution rather than a one-hot selected action. A configurable
temperature turns those visits into a soft target, and rollout samples the
executed action from that target.

A searched learner transition is deliberately excluded from the PPO ratio
loss because its behavior policy is the search distribution, not the raw
network distribution stored in `old_log_prob`. It remains eligible for the
critic target and receives a policy cross-entropy loss against the root visit
distribution. Non-searched learner transitions retain ordinary clipped PPO:

```text
loss = PPO(non-search transitions)
     + learner_search_policy_coefficient * CE(PUCT visits, policy)
     + value_coefficient * value loss
     - entropy_coefficient * entropy
```

Training reports include `mcts_policy_loss`, `mcts_policy_kl`,
`mcts_target_entropy`, `mcts_top1_agreement`, `mcts_target_fraction`, and the
separate PPO/MCTS optimizer-token counts. A 100% learner-search test is part of
the suite specifically to prove that the PPO ratio path receives zero policy
tokens while value and search-distillation updates remain finite.

The first intended throughput configuration is frequent shallow search:
25% learner decisions, four determinizations, and 8 simulations per
determinization. This averages eight simulations per environment decision,
only 1.56x the search work of the historical 2% x 4 x 64 experiment, while
producing enough concurrent roots to exercise the shared service. Both raw
policy and search-assisted strength must be reported; only raw-policy gains
demonstrate that search knowledge was distilled into the network.

### 2026-08-19 learner-search throughput result

The intended D4/S8 configuration was run for a short 8,192-step continuation
of all six 30M lineages on the two-GPU server. Each trainer used four rollout
workers and its own four-process search service; three trainers shared each
GPU. All six runs completed without a trainer error or illegal-action failure.

- Per-lineage throughput ranged from 5.28 to 6.11 agent steps/s (median 5.69),
  for a summed concurrent rate of 34.27 steps/s. Including startup and the
  final straggler, the six-run wall-clock rate was 30.68 steps/s.
- The 25% gate attempted search on 6,324 of 25,483 eligible learner decisions
  (24.82%), but determinization succeeded on only 2,318. Thus only 9.10% of
  eligible learner decisions produced a PUCT target; 4,006 attempts followed
  the explicit policy fallback path.
- The service averaged 1.34 roots per batch. CPU search did fuse leaves
  (73,688 leaves in 5,171 evaluator calls, 14.25 leaves/call), but roots from
  different trainers could not share a service.
- Central rollout orchestration spent 87.44% of measured collection time
  waiting for worker messages. PPO updates were only about 0.4% of one
  representative lineage's pipeline wall time, so a larger optimizer batch is
  not the missing throughput lever for this configuration.

This result passes the correctness gate but fails the scale gate. A six-lineage
10M experiment would take roughly 20 days at the measured aggregate rate, so
it should not be started with this blocking per-trainer topology. The next
performance slice is a shared per-GPU service plus a cheap determinization
eligibility preflight; support for generated/fused and deck-mutated private
states must also expand before the configured 25% gate can yield close to 25%
training targets. The machine-readable summary is
`data/reports/known_deck_mcts/server_learner_puct_throughput_20260819.json`.

### 2026-08-19 determinization-preflight A/B

Profiling the failed scale gate exposed a more severe issue than root batch
size: every expected `KnownDeckDeterminizationError` closed the otherwise
healthy persistent executor and restarted all four CPU search processes. One
unsupported hidden card could also reject other compatible roots already
coalesced into the same `search_many` call.

The optimized path runs a non-mutating structural preflight inside the rollout
worker before pickling the environment. An ineligible root sends only its
small reason code and immediately uses the raw-policy action. As a second line
of defence, the global service treats a determinization rejection as
recoverable and keeps its process pool hot. Public-observation and root-mask
invariance are still checked on the sampled worlds; no search correctness
guard was removed.

The same six lineages and exactly the same 25% D4/S8 runtime configuration were
then repeated for 8,192 requested steps each:

- summed concurrent throughput rose from 34.27 to 183.60 steps/s (5.36x);
  end-to-end wall throughput rose from 30.68 to 164.55 steps/s (5.36x);
- persistent executor resets were zero, and the six stderr logs were empty;
- worker-message waiting fell from 87.44% to 30.36% of collection time;
- preflight itself used only 0.43 seconds across all six runs and avoided
  2,302 full snapshots; snapshot time fell from 111.91 to 71.67 seconds;
- 3,832 of 24,952 eligible learner decisions received a search target
  (15.36%), versus 9.10% before. Only 17 batched roots reached the service and
  were rejected by the deeper invariance check.

At the measured rate, six 10M continuations are now roughly a 3.8-day
steady-throughput job, or 4.2 days using the complete short-run wall rate. The
implementation still costs about 32% versus the historical 269.03 steps/s
non-comparable reference, but it no longer fails the practical scale gate.
Cross-trainer service ownership is therefore deferred until a new profile
shows that it beats the complexity of centralizing six distinct learner
models. The next cheaper levers are compact search snapshots and broader
determinization coverage. The complete A/B summary is
`data/reports/known_deck_mcts/server_learner_puct_preflight_ab_20260819.json`.

### 2026-08-20 worker and compact-snapshot A/B

The same six B-30M lineages were used to tune host-side concurrency without
changing the 25% learner-search gate or D4/S8 search budget. Six rollout
workers plus two persistent search workers per trainer was the stable host
sweet spot. Eight rollout workers produced no summed-throughput gain and a
worse end-to-end wall rate, while five rollout/three search workers lost
throughput. With the winning 6/2 split, a 20 ms root-coalescing window beat
both 5 ms and 50 ms; the longer window made slightly larger batches but added
more worker waiting than it saved.

The compact snapshot path was then compared against the unmodified 6/2/20 ms
baseline for the same 4,096 requested steps per lineage. Both runs had exactly
13,586 eligible learner decisions, 3,323 search attempts, 2,015 completed
search targets, and zero executor resets.

- summed per-lineage throughput increased from 199.02 to 221.72 agent
  steps/s (+11.41%);
- median lineage throughput increased from 32.16 to 35.34 steps/s (+9.88%);
- full-run wall throughput increased from 162.21 to 172.24 steps/s (+6.19%);
- repeated search payloads fell from 2.667 GB to 526.6 MB (-80.26%);
- worker search serialization fell from 37.95 to 8.71 seconds. Restoring the
  compact snapshots centrally cost 7.43 seconds, so the end-to-end gain
  remains positive after accounting for the new work;
- the service still completed 14.83% of all eligible learner decisions and
  averaged 1.55 roots per service batch, so the speedup did not come from
  silently doing less search.

The machine-readable comparison is
`data/reports/known_deck_mcts/server_learner_puct_snapshot_cache_ab_20260820.json`.

### 2026-08-20 tree-worker template-cache A/B

The remaining parent-to-tree-worker command path still attached a complete
pickled environment to every root even though each persistent tree process
already cached workspaces by deck/configuration compatibility. The command
template is now optional. Parent and worker maintain matching 32-entry LRU
caches, seeded when the process starts or is reconfigured. A full template is
serialized and sent only when one worker sees a compatibility key for the
first time; a cache miss without a template fails explicitly. Training timing
now records cache hits, misses, serializations, and payload bytes.

The same six B-30M lineages and 6 rollout / 2 search / 20 ms D4/S8
configuration were repeated twice for 4,096 requested steps per lineage. The
first run exactly matched the compact-snapshot baseline's 13,586 eligible
decisions, 3,323 attempts, and 2,015 completed targets:

- summed throughput rose from 221.72 to 226.17 steps/s (+2.01%);
- wall throughput rose from 172.24 to 177.73 steps/s (+3.19%);
- 3,382 of 4,030 tree commands used the cache, so 83.92% omitted the complete
  environment; only 324 unique compatibility templates were serialized and
  sent 648 times across the two tree workers;
- executor resets remained zero.

An identical repeat reached 235.45 summed and 189.84 wall steps/s, with 3,380
hits, 648 misses, 324 serializations, and zero resets. It completed 2,014 rather
than 2,015 search targets, so the first run is the strict like-for-like claim.
Across both candidates, mean summed throughput was 230.81 steps/s (+4.10%) and
pooled wall throughput was 183.59 steps/s (+6.59%). The optimization is kept,
but the conservative demonstrated gain is the first run's +2.01% summed and
+3.19% wall result because short concurrent runs retain host-scheduling noise.
The machine-readable comparison is
`data/reports/known_deck_mcts/server_tree_template_cache_ab_20260820.json`.

### 2026-08-20 per-GPU cross-seed service experiment

The first cross-seed implementation places the three trainers assigned to one
GPU in one process. They borrow one six-process tree service. Each root retains
its own evaluator, and leaf partitions are grouped by model identity before
inference and reassembled in original worker order. The service therefore
never evaluates one seed's leaf with another seed's weights. Trainer shutdown
also does not close a service still borrowed by sibling lineages. The old
one-process-per-seed launcher remains the default; the grouped path requires
`--shared-search-per-gpu`.

A six-lineage server smoke deliberately used a 25% learner-search gate and
1x16 search so cross-seed batching would be measurable. The implementation
worked: batches reached all three models on each GPU, averaged 2.02--2.09
models and 3.59--3.85 roots, and peaked at 15--17 roots. Search completions
were effectively matched (957 shared versus 959 independent).

The throughput decision was nevertheless a clear rejection:

- summed lineage throughput fell from 240.72 to 107.04 steps/s (-55.53%);
- full-run wall throughput fell from 169.39 to 88.01 steps/s (-48.04%);
- median lineage throughput fell from 40.70 to 17.64 steps/s (-56.66%);
- summed ordinary central-policy forward time rose from 140.49 to 365.59
  seconds, while worker-message wait rose from 70.60 to 233.19 seconds.

The failure is not incorrect MCTS routing. It comes from putting three complete
Python trainer loops and their ordinary rollout inference in one process to
make an in-memory service shareable. That removes process isolation and
creates much more host/GPU scheduling contention than cross-seed root fusion
saves. The grouped path is retained only as an opt-in reference and must not
be used for long training.

The next valid architecture must keep the three seed trainers in separate
processes and move only the search broker/tree pool across the boundary. That
requires either bidirectional leaf-evaluation IPC back to each owning trainer,
or a broker-side model cache with explicit weight-generation synchronization.
It should be implemented only as a separate candidate with the independent
240.72 summed / 169.39 wall steps/s run as its acceptance baseline. The
machine-readable result is
`data/reports/known_deck_mcts/server_shared_search_per_gpu_ab_20260820.json`.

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
default. The later same-process per-GPU prototype did pool requests from three
seed models correctly, but failed its throughput gate. The next admissible
slice must retain separate trainer processes and share only a cross-process
search broker/tree pool.
