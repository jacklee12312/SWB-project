# PPO League 7M → 20M 长任务

## 目标

以已经完成的 G8 六个 7M lineage 为冻结起点，继续按同步 League/PFSP
训练到 G21（名义 20M）。本任务只做 scaling，不把中途胜率、审计结果或
截断率作为停机门。

基线 Git checkpoint：`9e9a7be`。

## 固定配置

- lineage：`20260903`～`20260908`，共 6 个；
- 每个 lineage 追加 13,000,000 agent steps，总预算 78,000,000；
- 每代追加 1,000,000 agent steps；所有六个 lineage 完成后才发布下一代；
- 对手池：70% 当前代 hard-PFSP、20% 上一代均匀、10% G0 根模型均匀；
- G8 起点先用新种子做一次 15 对 × 98 局配权；
- G9～G20 发布后各刷新一次 PFSP，G21 终点不再刷新；
- 训练：18 rollout workers、每 worker 1 个 PyTorch CPU 线程、中央合批等待
  3 ms；
- 中央 rollout 推理启用 `torch.compile`，PPO learner 保持 eager；
- 每 250,000 agent steps 保存可恢复 checkpoint；
- 质量门、遗忘审计、固定对手期中考试和 plateau early-stop 全部关闭；
- 截断只记录，不停机；非法动作、action-mask mismatch、非有限指标、
  checkpoint/manifest 不一致、子进程异常仍视为技术故障并停机。

机器可读合同：

- `data/reports/league_training/scale_20m/contract.json`
- `data/reports/league_training/scale_20m/schedule.json`
- `data/reports/league_training/scale_20m/source_generation_008_population_manifest.json`

训练 checkpoint 写入 `data/checkpoints/ppo_league_scale_20m/`；逐局评估、训练
日志和运行状态写入 `data/reports/league_training/scale_20m/generations/`。两者
都是本地大体积运行产物，不进入 Git。

## 启动与恢复

先验证冻结合同：

```powershell
.\.venv\Scripts\python.exe -X utf8 -m scripts.run_ppo_league_scale_20m --prepare-only
```

后台任务使用同一个模块启动。若进程意外退出，重新执行同一命令即可从每个
lineage 最新的 `step_*.pt` 或 `final.pt` 继续；已经存在且通过哈希与步数校验的
训练报告和 PFSP 对局会被复用。
