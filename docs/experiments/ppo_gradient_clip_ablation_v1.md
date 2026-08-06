# PPO 梯度裁剪最小消融 v1

三个代表 lineage 从各自冻结 G1 起点运行 50K agent steps；四组共享同一 fork seed、对手池与评估 seed，只改变表中声明的 PPO 因素。

| 条件 | 梯度裁剪率 | EV 后半段 | mean KL | policy clip | 评估胜率 | 相对基线 |
|---|---:|---:|---:|---:|---:|---:|
| baseline: grad=0.5, lr=1e-4 | 93.5% | 0.4063 | 0.0141 | 5.2% | 52.7% | +0.0pp |
| max_grad_norm=1.0 | 34.2% | 0.4145 | 0.0246 | 7.5% | 47.3% | -5.4pp |
| max_grad_norm=2.0 | 4.4% | 0.3878 | 0.0319 | 7.9% | 49.0% | -3.7pp |
| learning_rate=5e-5 | 97.0% | 0.3881 | 0.0063 | 3.1% | 52.7% | +0.0pp |

## 结论

- 诊断代码：`high_clip_fraction_not_evidence_of_aggressive_ppo`
- 原配置 PPO 更新指标稳定：True
- 可进入更大确认实验的放宽阈值：[]
- 本实验不会自动修改默认超参；98 局仅用于排除明显伤害。

通俗地说，原配置虽然经常“踩刹车”，但策略实际移动幅度、critic 和安全指标都
正常。放宽刹车只让更新幅度变大，没有带来可见收益。因此高裁剪率本身不是 G2
退化的证据，也不再作为单独停机条件。默认值保持 `max_grad_norm=0.5`、
`learning_rate=1e-4`。

机器结果：`data/reports/league_training/gradient_clip_ablation_v1/summary.json`。
