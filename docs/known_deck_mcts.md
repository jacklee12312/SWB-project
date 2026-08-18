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
