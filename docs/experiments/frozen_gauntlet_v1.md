# 冻结绝对强度 Gauntlet v1

状态：`completed`；完成 342/342 组、33516 局。

## Generation 有向胜率

| Learner \ Opponent | G0 | G1 | G2 |
|---|---:|---:|---:|
| G0 | 53.20% | 50.31% | 55.22% |
| G1 | 53.97% | 54.00% | 56.29% |
| G2 | 53.80% | 49.49% | 54.39% |

## 对冻结 G0 population 的绝对分数

| Generation | Mean | Median | IQM proxy | 95% CI |
|---|---:|---:|---:|---:|
| G0 | 53.19% | 53.53% | 53.59% | 51.42%–54.61% |
| G1 | 53.97% | 54.25% | 54.00% | 52.38%–55.53% |
| G2 | 53.78% | 54.38% | 54.40% | 49.15%–57.87% |

## 安全与限制

- 非法动作：0；mask mismatch：0；截断：0。
- 98 局/格用于建立完整尺子；接近晋级门的比较仍需补到 196 局。
- random legal 只作管线下限；确定性规则 bot 尚待实现。
- 本次 seed 属于最终 gauntlet 分区，禁止用于 PFSP 配权或调参。

机器结果：`data/reports/league_training/frozen_gauntlet_v1/summary.json`。
