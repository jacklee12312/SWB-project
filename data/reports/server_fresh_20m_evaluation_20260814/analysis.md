# Server fresh-league 20M evaluation

Completed **57/57 jobs** and **7,056 games**. All six lineages were trained from scratch to 20M agent steps.

## Main results

| Evaluation | Score | 95% CI | Relative Elo | Games |
|---|---:|---:|---:|---:|
| 20M population vs fresh 1M population | 57.65% | 56.02%–59.27% | +53.6 | 3,528 |
| 20M population vs heuristic-v1 | 65.99% | 62.06%–69.70% | +115.1 | 588 |

The 20M population therefore shows a real pooled gain over 1M, but the gain is not uniform across lineages or opponents.

## Per-lineage results

| Seed | Internal 20M score | vs all 1M | vs heuristic-v1 | Tactical Top-1 |
|---:|---:|---:|---:|---:|
| 20261005 | 55.82% (52.69%–58.90%) | 62.07% (58.09%–65.91%) | 72.45% | 1/3 |
| 20261006 | 52.86% (49.73%–55.97%) | 56.12% (52.08%–60.08%) | 65.31% | 0/3 |
| 20261001 | 50.41% (47.28%–53.53%) | 58.16% (54.14%–62.08%) | 67.35% | 2/3 |
| 20261002 | 47.76% (44.64%–50.89%) | 57.48% (53.45%–61.42%) | 72.45% | 1/3 |
| 20261004 | 46.84% (43.73%–49.97%) | 53.23% (49.19%–57.23%) | 58.16% | 2/3 |
| 20261003 | 46.33% (43.22%–49.46%) | 58.84% (54.82%–62.75%) | 60.20% | 0/3 |

Seed **20261005** is the best overall match-strength checkpoint here: 55.82% inside the 20M population, 62.07% against all 1M anchors, and 72.45% against the rule bot. It still passes only 1/3 tactical Top-1 cases; seed 20261001 has the best tactical count at 2/3.

## 20M internal round-robin matrix

Rows are the acting 20M model; columns are the opposing 20M model. Each off-diagonal matchup has 196 mirrored games.

| Seed | 20261001 | 20261002 | 20261003 | 20261004 | 20261005 | 20261006 |
|---:|---:|---:|---:|---:|---:|---:|
| 20261001 | 50.00% | 51.53% | 55.61% | 51.53% | 43.37% | 50.00% |
| 20261002 | 48.47% | 50.00% | 50.00% | 50.00% | 45.92% | 44.39% |
| 20261003 | 44.39% | 50.00% | 50.00% | 47.45% | 42.35% | 47.45% |
| 20261004 | 48.47% | 50.00% | 52.55% | 50.00% | 42.35% | 40.82% |
| 20261005 | 56.63% | 54.08% | 57.65% | 57.65% | 50.00% | 53.06% |
| 20261006 | 50.00% | 55.61% | 52.55% | 59.18% | 46.94% | 50.00% |

## 20M versus fresh 1M matrix

Each cell has 98 mirrored games. Rows are 20M models; columns are 1M opponents.

| Seed | 20261001 | 20261002 | 20261003 | 20261004 | 20261005 | 20261006 |
|---:|---:|---:|---:|---:|---:|---:|
| 20261001 | 59.18% | 66.33% | 52.04% | 56.12% | 56.63% | 58.16% |
| 20261002 | 58.16% | 58.16% | 56.12% | 64.29% | 52.04% | 56.12% |
| 20261003 | 58.16% | 64.29% | 53.06% | 53.06% | 61.22% | 63.27% |
| 20261004 | 47.96% | 60.20% | 44.90% | 63.27% | 47.96% | 55.10% |
| 20261005 | 64.29% | 66.33% | 63.27% | 60.20% | 62.24% | 56.12% |
| 20261006 | 55.10% | 52.04% | 62.24% | 56.12% | 56.12% | 55.61% |

## Fixed tactical cases

| Case | Mean preferred probability | Top-1 passes | Range |
|---|---:|---:|---:|
| Avoid self-board wipe | 79.04% | 4/6 | 0.00%–100.00% |
| Zoe survival line | 32.04% | 2/6 | 0.00%–99.21% |
| Empty board: save Extra PP | 0.15% | 0/6 | 0.00%–0.69% |

Interpretation: the AOE case is mostly learned, the Zoe survival line is seed-dependent, and every model still strongly prefers wasting Extra PP on turn one. Scaling alone did not teach that resource-planning concept.

## Safety

- Terminated normally: 7,056/7,056
- Truncated: 0
- Illegal actions: 0
- Action-mask mismatches: 0 / 548,259 checks

## Bottom line

The new training run did not fail: aggregate playing strength increased substantially from 1M to 20M, and seed 20261005 is the current best server checkpoint. But the tactical suite shows the same core limitation as before—long-horizon resource planning is not reliably learned. The right next comparison is direct head-to-head against the previous local 7M/20M anchors plus additional independent evaluation master seeds, not another blind scale-up.

Statistical note: Wilson intervals treat games as independent. Shared deck and seed schedules can make these intervals optimistic; use them as screening evidence rather than a final publication-grade claim.
