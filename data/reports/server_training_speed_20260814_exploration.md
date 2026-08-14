# 服务器训练速度与 PFSP 深化探索（2026-08-14）

## 结论

- 生产拓扑继续使用每任务 48 workers、5 ms 中央合批、每张 GPU 三个任务和默认 Inductor 中央推理编译。
- 当前不采用 CUDA Graph、`max-autotune`、推理 TF32/FP16/BF16、learner TF32 或 learner compile。
- 最值得继续验证的配置是：中央推理保持 FP32，learner 使用 FP16，`minibatch_sequences=20`。
- 该配置完成了六任务各 100K steps 的稳定性测试，稳态合计为 2566.6 steps/s；所有源 checkpoint 未变，PPO 指标均为有限值，显存峰值约 33.5 GiB。
- FP16 会改变学习轨迹：相同 rollout 的一次更新后，模型参数最大绝对差约 0.00633。因此它还不是默认配置，下一步必须做配对三 seed 学习与固定强度评估。

## 主要测速

| 候选 | 六任务稳态 steps/s | 结论 |
|---|---:|---|
| 当前近似基线：FP32、mb8 | 2183.3 | 参考 |
| FP32、mb16 | 2279.2 | 小幅提升，但显存紧张 |
| FP16、mb16 | 2513.4 | 进入学习门禁 |
| FP16、mb20 | 2590.2 | 首选候选 |
| FP16、mb24 | 2605.7 | 收益很小、显存更多 |
| FP16、mb32 | 2643.7 | 峰值约 47.1/47.5 GiB，不适合长跑 |
| eager 中央推理 | 2006.3 | 慢于现有编译 |
| 默认 Inductor | 2287.1 | 保留 |
| CUDA Graph / reduce-overhead | 536.4 | 动态 batch 导致反复捕获，拒绝 |
| max-autotune、无 Graph | 2159.6 | 冷启动和稳态都不占优 |

六任务各 100K 的 FP16+mb20 运行中：稳态合计 2566.6 steps/s；整组含冷启动为 1748.2 steps/s；中位 KL 为 0.00984，最大 KL 为 0.0358，中位 policy clip fraction 为 0.0448，中位 explained variance 为 0.493。按稳态和已测冷启动估算，六 lineage 的一代 1M 约可从 50 分钟降到 41 分钟左右，仍需真实 1M 长跑确认。

## 各路线判断

### 异步流水线

当前同卡三个独立 lineage 已通过 MPS 并行，启动间隔 1/2/3 秒的稳态结果分别为 2299.1、2283.4、2300.4 steps/s，差异属于噪声；继续扩大错峰没有收益。

真正的单-lineage actor/learner 异步理论上仍可能隐藏 collect/update 空洞，但会让 rollout 落后一个 policy generation。实现时必须保存 behavior log-prob、限制最大 lag、队列深度为 1，并进行至少三 seed 的学习和固定对阵门禁，不能当成纯工程优化。

### TF32 与混合精度

推理侧 TF32 没有速度收益，并出现约 1.56% 的 argmax 翻转；推理 FP16/BF16 更慢且数值门禁失败，因此中央出牌推理继续 FP32。

learner-only FP16 有明确收益：六任务短跑比 FP32+mb16 快约 10.3%；相同 rollout 的三次配对更新中，中位耗时从 3.567 秒降到 3.292 秒，所有 metrics 和参数均有限。learner TF32 不节省显存，并在六任务中出现一次 OOM，且收益被 FP16 支配。

### CUDA Graph 与 kernel fusion

现有默认 `torch.compile` 已提供中央推理 kernel fusion，在服务器上相对 eager 提升约 14%。CUDA Graph 因 batch 1～37 的动态形状反复捕获，稳态反而下降约 76%。即使设置 8 个固定 shape bucket，依据真实 1M batch 直方图仍需约 18% padding，并可能形成每进程多个对手模型乘多个 bucket 的图缓存。

learner compile 先后在两个离散计数投影处触发 PyTorch int64/autograd 编译断言。它不是简单开关，需要在独立分支系统清理所有 count projection dtype、补编译等价测试后再测。当前不继续逐点修补。

## PFSP 目前实际测到了什么

服务器 20M 最后一代中，每个 learner 只有 12 个正权重对手：

- 80% 来自 generation 18 的六个模型；
- 20% 来自 generation 17 的六个模型；
- generation 0～16 的总权重为 0。

`hard alpha=1` 在 generation 18 的胜率矩阵上产生的有效最新对手数约为 5.89～5.97（满值为 6），实际非常接近均匀抽样。因此这次结果只能说明“近两代循环自博弈”存在遗忘和波动，不能说明长期 archive PFSP/League 已经走到尽头。

## 下一轮 PFSP 对照建议

1. 从当前 20M 六模型分出两条 2M 对照分支：A 保持当前 80/20、alpha=1；B 使用长期 archive PFSP v2。
2. PFSP 每 2M 刷新一次，不再每 1M 因 98 局噪声频繁重排。
3. v2 使用 60% 最新模型、40% 分层历史模型；每个 learner 仍只保留 12 个正权重模型，避免模型缓存膨胀。
4. 六个 archive 槽位固定为：两个 recent、两个被遗忘或对局风格差异大的中期/log-spaced checkpoint、两个 root/早期 checkpoint。
5. 最新模型采用带后验收缩的 hard alpha=2；不直接使用 alpha=4，因为 98 局估计的误差会被过度放大。
6. 战术案例、冻结 3M/7M/20M 模型和规则 AI 只用于诊断与 archive 选择，不写进 shaped reward。
7. 不再因为一个 lineage 失败而停掉整代；父代和特化模型继续保留在 archive。
8. 若 v2 能减少遗忘，再把六个 lineage 分成四个 main、一个 latest exploiter、一个 historical exploiter，真正制造策略角色差异。

## 服务器证据

完整汇总：

- `/home/hoo/.local/share/runtime-cache/workspace/data/reports/server_training_speed_20260814/exploration_summary.json`
- `/home/hoo/.local/share/runtime-cache/workspace/data/reports/server_training_speed_20260814/exploration_summary.md`

原始目录包括 `topology_grid/`、`compile_mode_grid/`、`learner_amp_grid/`、`learner_amp_minibatch_grid/`、`phase_stagger_grid/` 和 `fp16_mb20_100k/`。所有性能运行均使用只读源 checkpoint；报告中的 checkpoint unchanged gate 均通过。
