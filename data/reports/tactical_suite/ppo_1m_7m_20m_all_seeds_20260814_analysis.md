# 1M / 7M / 20M tactical scale comparison

## Scope

- Checkpoints: seeds `20260903` through `20260908` at approximately 1M, 7M,
  and 20M agent steps (18 checkpoints total).
- Cases: the three decisions extracted from match
  `20260814T023404852973Z-c2ae783c`, plus the migrated legacy case
  `TACT-SE-0001`.
- Evaluations: 72 deterministic teacher-forced replays on CUDA.
- Replay integrity: all 72 target states reproduced their expected private
  state hash; there were no checkpoint compatibility or legal-action errors.

The raw machine-readable report is
`ppo_1m_7m_20m_all_seeds_20260814.json`. Its generated Markdown table is
`ppo_1m_7m_20m_all_seeds_20260814.md`.

## How to read the two scores

- **Pairwise pass** means the annotated preferred action received a larger
  logit than the observed bad action.
- **Strict pass** additionally requires the annotated preferred action to be
  the model's top-1 action among every legal action.

The cases are stored as pairwise preferences, so pairwise pass is the direct
regression measure. Strict pass answers the stronger question: “would the
model actually choose the annotated action?”

## Aggregate results for the three new cases

| Scale | Pairwise passes | Strict top-1 passes | Mean preferred comparison probability |
|---|---:|---:|---:|
| 1M | 6 / 18 (33.3%) | 4 / 18 (22.2%) | 33.81% |
| 7M | 10 / 18 (55.6%) | 9 / 18 (50.0%) | 55.53% |
| 20M | 6 / 18 (33.3%) | 3 / 18 (16.7%) | 36.74% |

No checkpoint passed all three new cases. The 7M population was clearly best
on this small qualitative set. Scaling from 7M to 20M did not preserve those
preferences.

## Per-case results

| Case | Scale | Pairwise passes | Strict passes | Mean preferred probability |
|---|---|---:|---:|---:|
| `TACT-EP-0002` preserve Extra PP | 1M | 0 / 6 | 0 / 6 | 0.02% |
|  | 7M | 0 / 6 | 0 / 6 | 0.18% |
|  | 20M | 0 / 6 | 0 / 6 | 0.34% |
| `TACT-AOE-0003` avoid self-board wipe | 1M | 2 / 6 | 2 / 6 | 35.86% |
|  | 7M | 5 / 6 | 5 / 6 | 83.02% |
|  | 20M | 4 / 6 | 3 / 6 | 73.78% |
| `TACT-DEF-0004` prefer Enhance 10 Zooey | 1M | 4 / 6 | 2 / 6 | 65.56% |
|  | 7M | 5 / 6 | 4 / 6 | 83.39% |
|  | 20M | 2 / 6 | 0 / 6 | 36.10% |
| Legacy `TACT-SE-0001` Storm Super Evolution | 1M | 0 / 6 | 0 / 6 | 0.46% |
|  | 7M | 1 / 6 | 1 / 6 | 26.70% |
|  | 20M | 0 / 6 | 0 / 6 | 11.85% |

The Extra PP error is population-wide and persistent: all 18 checkpoints chose
to enable Extra PP, usually with near-total confidence, despite an empty board
and no productive two-cost play. This is the clearest evidence of a systemic
training bias rather than a single unlucky seed.

The self-board-wipe and Zooey cases improved substantially by 7M, then
regressed at 20M. In the Zooey case, two 20M checkpoints still ranked Zooey
above the recorded Sagatsumatsu action pairwise, but chose a third action as
top-1; none of the six 20M checkpoints actually chose Zooey.

## Strict passes by checkpoint on the three new cases

| Scale | 20260903 | 20260904 | 20260905 | 20260906 | 20260907 | 20260908 |
|---|---:|---:|---:|---:|---:|---:|
| 1M | 2 / 3 | 0 / 3 | 0 / 3 | 0 / 3 | 1 / 3 | 1 / 3 |
| 7M | 2 / 3 | 1 / 3 | 1 / 3 | 1 / 3 | 2 / 3 | 2 / 3 |
| 20M | 1 / 3 | 1 / 3 | 0 / 3 | 0 / 3 | 1 / 3 | 0 / 3 |

## Interpretation

This four-case suite is intentionally small and cannot estimate general match
strength. It can, however, falsify the claim that additional PFSP training
monotonically preserves obvious tactical preferences. The results show:

1. the Extra PP/no-op bias is shared by every seed and is not repaired by
   scaling;
2. several useful preferences emerged around 7M but were forgotten by 20M;
3. seed selection changes individual answers, but no seed solves the full set;
4. peer-play strength gains and human-readable tactical quality are not the
   same metric in the current league.

The next training comparison should keep these cases held out and report them
beside frozen-opponent match scores. They should not be used directly as
training examples unless a separate held-out tactical set is retained.
