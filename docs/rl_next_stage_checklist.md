# SWB RL 下一阶段完整 Checklist

最后更新：2026-08-06

## 总目标

下一阶段按以下顺序推进：

1. 用新 PPO/critic 指标完成短程诊断；
2. 建立能衡量绝对强度的冻结评估尺子；
3. 实现六 lineage 同步进步的 League 2.0；
4. 在学习曲线健康后从 1.5M 扩展到 3M，再决定是否进入 5M–10M；
5. 在同一基线上依次消融 GRP、NFSP、Oracle Guiding 和 DeepNash/R-NaD；
6. 将人类数据和 SWB Vision 作为并行支线，不阻塞自博弈主线。

核心原则：先证明“测得准”，再证明“训练稳定”，最后增加算力和算法复杂度。
训练胜率、单一 Elo、单个最佳 seed 和 League 内部均衡都不能单独证明模型变强。

## 已知事实与当前边界

- [x] G2 六条 lineage 均完成约 1.25M → 1.50M 训练和评估。
- [x] G2 对冻结 G0 合计 582/1176（49.49%），低于 G1 的 52.38%。
- [x] G2 对完整 G1 population 的直接筛查为 1734/3528（49.15%）。
- [x] G2 seed 20260903 对冻结 G0 为 78/196（39.80%），因此触发旧门控。
- [x] PPO 已补充 explained variance、KL、policy clip、原始 advantage、
  return/value 分布和梯度裁剪诊断；这些数据仅对后续训练可用。
- [x] G2 精简事实报告和机器摘要已保存；完整原始对局和 checkpoint 不进入 Git。
- [ ] 当前 League 分支合并到稳定基线前，不启动新的正式大规模训练。

依据：

- `docs/experiments/g2_league_20260806.md`
- `data/reports/league_training/g2_public_summary.json`
- `docs/ppo_diagnostics.md`

## Checklist 使用规则

- [ ] 每次实验在启动前冻结：代码 commit、数据库/规则/牌组、Observation、
  action schema、模型架构、源 checkpoint SHA-256、训练 seed、评估 seed、对手池
  manifest、训练步数和主指标。
- [ ] 每个算法实验同时报告全部 seed；不得删除失败 seed 后只汇报最佳结果。
- [ ] 调参、PFSP 配权和最终评估使用互不重叠的随机 seed 集合。
- [ ] 训练继续使用 sparse terminal reward；辅助目标必须单独开关并记录权重。
- [ ] 一次正式消融只改变一个主要因素。
- [ ] 所有胜率包含 95% CI；种群至少报告逐 lineage、median、IQM、paired
  bootstrap CI、最差 matchup 和 performance profile。
- [ ] checkpoint 每 250K agent steps 保存；低成本诊断可以更频繁写日志。
- [ ] 正式冻结 gauntlet 每增加 1M agent steps 执行一次，不再每 100K 做完整审计。
- [ ] 非法动作、action-mask mismatch、NaN/Inf 属于立即停机错误。
- [ ] 原始逐局/逐 checkpoint 报告留在本地 ignored 目录；Git 只保存实验合同、
  精简摘要、聚合矩阵、源文件哈希和结论说明。

---

# 阶段 1：PPO/critic 短程诊断

目标：在扩大训练量之前，判断旧退化主要来自 critic 失效、PPO 更新过猛，还是
正常的 seed/对手采样分化。

## 1.1 冻结诊断实验

- [x] 选择同一代、同规则的六个源 checkpoint；优先使用 G1 约 1.25M，避免把
  已知退化的 G2 结果当作统一起点。
- [x] 六条 lineage 使用相同 Observation、架构、PPO 超参、牌组调度和冻结对手池。
- [x] 每条运行 100K agent steps；首轮结果不清晰时扩展到 200K，不直接扩到 1M。
- [x] 每条 lineage 使用独立训练随机 seed，但共享同一不可变实验 manifest。
- [x] 不在本阶段加入新 reward、GRP、NFSP、搜索或人类数据。

建议产物：

- `data/reports/league_training/diagnostic_probe_v1/experiment_manifest.json`
- `data/reports/league_training/diagnostic_probe_v1/summary.json`
- `docs/experiments/ppo_diagnostic_probe_v1.md`

## 1.2 必须记录的指标

- [x] `policy_loss`、`value_loss`、`entropy`。
- [x] `explained_variance`、`value_mean/std`、`return_mean/std`、`value_bias`。
- [x] `advantage_raw_mean/std/min/max`。
- [x] `approx_kl`、`clip_fraction`。
- [x] `grad_norm`、`grad_norm_max`、`grad_clip_fraction`。
- [x] episode return、episode 长度、训练截断率、各类对手选择次数。
- [x] rollout/PPO update/forward/token 构造耗时及 CPU/GPU/RAM。

## 1.3 诊断门

- [x] 任一非有限指标、非法动作或 mask mismatch：立即停止并修复。
- [x] 多数 lineage 在后半段 `explained_variance <= 0`：先修 critic/目标尺度，
  不进入 scaling。
- [x] `approx_kl`、`clip_fraction` 或 `grad_clip_fraction` 连续多个 update 突增：
  用学习率、epoch、minibatch 和 advantage/return 分布做最小消融。
- [x] 指标健康但胜率仍分化：将问题归入对手分布、非传递性和正常 seed 方差，
  进入阶段 2/3，不为了追平某个 seed 反复调 PPO。
- [x] 保存所有六条结果和异常时间点；不得只保存平均值。

阶段 1 结论（2026-08-06）：六条 critic 后半段 explained variance 均为正，
KL/policy clip 无持续异常。三 lineage、四条件、共 600K steps 的配对消融证明
高 `grad_clip_fraction` 来自严格的 `max_grad_norm=0.5`，不能单独判为 PPO
更新过猛；放宽到 1.0/2.0 会提高 KL 且未显示筛查强度收益。保留原默认值并进入
冻结 gauntlet。证据见 `docs/experiments/ppo_diagnostic_probe_v1.md` 和
`docs/experiments/ppo_gradient_clip_ablation_v1.md`。

完成标准：能用日志明确回答 critic 是否提供有效排序信号、PPO 每次更新是否过猛，
以及退化发生前是否出现共同异常。

---

# 阶段 2：冻结绝对强度 Gauntlet

目标：把“League 内部变均衡”和“对外真的变强”分开测量。

## 2.1 冻结对手与数据分区

- [ ] 纳入六个 G0、六个 G1、G2 的强/中/弱代表。
- [ ] 保留 random legal 作为管线下限，但不把它当晋级对手。
- [ ] 增加一个确定性的简单规则 bot；若暂未实现，明确标为待补锚点。
- [ ] 固定牌组、7x7 职业格、先后手、match seed 和最大步数。
- [ ] gauntlet manifest 保存所有 checkpoint 和配置 SHA-256。
- [ ] PFSP 调参 seed 与最终 gauntlet seed 完全隔离。

## 2.2 分层评估协议

- [ ] 98 局用于发现明显问题，不直接决定接近模型的晋级。
- [ ] 接近门槛或疑似退化的对局补到至少 196 局。
- [ ] 影响默认算法选择的最终比较覆盖固定 7x7、双方位置和公共 seed；按统计
  功效预注册局数，不能在看到结果后停止。
- [ ] 同时报固定锚点差值、完整 payoff matrix、内部 exploitability proxy、
  最差职业格和战术回放表现。

## 2.3 新晋级/淘汰门

- [ ] 种群晋级与单 lineage 保留分开判断。
- [ ] “显著提升”：固定 gauntlet 的 paired bootstrap 差值 95% CI 下界大于 0。
- [ ] “统计持平可继续”：CI 覆盖 0，但下界未越过预注册的实用退化界限。
- [ ] “种群退化”：CI 上界仍低于实用退化界限，停止晋级并诊断。
- [ ] 单个弱 lineage 可以淘汰、回滚或作为 exploiter 保留；不得因为一个弱 seed
  自动杀死其余健康 lineage。
- [ ] 实用退化界限和样本量在运行前通过 power analysis 写入 manifest。

建议产物：

- `data/reports/league_training/frozen_gauntlet_v1/manifest.json`
- `data/reports/league_training/frozen_gauntlet_v1/summary.json`
- `docs/experiments/frozen_gauntlet_v1.md`

完成标准：同一个候选在重复评估中结论稳定，并且“内部更均衡”不会被误写成
“绝对更强”。

---

# 阶段 3：League 2.0 共同进化

目标：让六个主 lineage、历史策略和专门克制者共同进步，避免长期只和冻结的
1M 陪练下棋。

## 3.1 League 角色

- [ ] 六个主 lineage：追求固定 gauntlet 上的总体强度。
- [ ] 每个 barrier 的当前代 population：跨 seed 互为对手。
- [ ] 历史 archive：保留强策略、独特克制策略和关键旧版本。
- [ ] 至少 1–2 个 exploiter：针对主模型的当前弱点训练，不参与主模型平均值冒充。
- [ ] 固定锚点：少量进入训练池用于监测遗忘，但不主导训练。

## 3.2 初始对手混合（待消融）

- [ ] 40%：当前代其他 seed。
- [ ] 20%：自己和其他 seed 的近期 checkpoint。
- [ ] 20%：PFSP 从历史 archive 选择的有效对手。
- [ ] 10%：exploiter。
- [ ] 10%：固定旧锚点。
- [ ] 比例写入不可变 manifest；一个 barrier 内不得因串行先后顺序改变池内容。
- [ ] 每次训练报告实际选择次数与目标概率的偏差。

这些比例只是 League 2.0 的首个可审计基线，不是论文给出的 SWB 最优值。

## 3.3 同步 barrier 与 PFSP

- [ ] 主 lineage 从同一个已发布 generation 开始训练。
- [ ] 当前 generation 的所有训练完成前，不允许先完成的 seed 进入其他 seed 的池。
- [ ] 每 250K 保存 checkpoint，但每 1M 才形成正式 generation barrier。
- [ ] barrier 结束后生成完整主 population payoff、冻结 gauntlet 和安全报告。
- [ ] PFSP 只使用调参分区 payoff 更新权重，不得读取最终评估结果。
- [ ] archive 有容量和保留理由；不能只保留 Elo 最高模型。
- [ ] exploiter 有独立角色、目标和淘汰规则。

## 3.4 League 2.0 验收

- [ ] 所有训练和评估零非法动作、零 mask mismatch、零 NaN/Inf。
- [ ] 固定 gauntlet 不退化，且至少一个 1M barrier 出现可复现提升。
- [ ] 内部 uniform exploitability proxy 不恶化，同时 effective population size
  不持续坍缩到单一策略。
- [ ] 最差职业格、战术案例和历史锚点没有同时恶化。
- [ ] 若内部指标改善但固定 gauntlet 不改善，判为对 League 过拟合，不继续加算力。

---

# 阶段 4：分级 Scaling

目标：只有在阶段 1–3 健康后才购买更多训练量。

## 4.1 1.5M → 3M

- [ ] 使用通过阶段 1–3 的 PPO+League 2.0 作为唯一基线。
- [ ] 六条主 lineage 继续到约 3M；checkpoint 每 250K，正式评估每增加 1M。
- [ ] 记录 agent steps 与墙钟时间，算法比较同时报告等 steps 和等时间结果。
- [ ] 每个 1M barrier 重新计算固定 gauntlet、population payoff 和诊断趋势。
- [ ] 不因一次 98 局筛查结果提前挑出“幸运 seed”。

## 4.2 3M → 5M–10M

- [ ] 只有 2M、3M 学习曲线仍上升时进入。
- [ ] 根据固定 gauntlet 强度、策略多样性和安全性选择 3–4 个主 lineage；保留
  至少一个 exploiter，不能只按单一胜率选种。
- [ ] 先到 5M 复评，再决定是否到 10M；不一次性承诺 100M。
- [ ] 连续两个 1M barrier 无实用提升：停止扩大，进入算法消融。
- [ ] critic/PPO 诊断转坏、固定锚点显著退化或 throughput 低于预算：暂停并诊断。

完成标准：形成带置信区间的 learning curve，能够回答额外 1M steps 带来的边际
收益，而不是只展示最终最佳 checkpoint。

---

# 阶段 5：算法消融顺序

所有算法从同一个冻结基线出发，至少 3 个训练 seed；使用相同训练量、对手池、
评估 seed 和模型容量，并额外报告等墙钟时间结果。

## 5.1 Global Reward Prediction（优先）

- [ ] 增加可开关的终局胜负辅助预测头/损失，不修改默认 sparse terminal reward。
- [ ] 预注册辅助损失权重和梯度流向。
- [ ] 比较 critic explained variance、长期战术案例、固定 gauntlet 和吞吐。
- [ ] 只有多 seed 改善且不是单纯增加计算量带来的差异时才保留。

## 5.2 NFSP

- [ ] 明确 best-response policy、average policy、reservoir/replay 数据和 anticipatory
  mixing 的实现边界。
- [ ] Observation 隐私和 action mask 对两种 policy 都保持一致。
- [ ] 与 PPO+League 2.0 比较循环克制、遗忘、固定 gauntlet 和样本效率。
- [ ] 不在同一实验同时加入 GRP，除非两者单独消融均已完成。

## 5.3 Oracle Guiding

- [ ] 先定义可信 oracle：规则 bot、离线搜索器或经过质量审计的人类标签。
- [ ] 没有可量化准确率的 oracle 时不启动此分支。
- [ ] 区分预训练、辅助损失和在线指导三种用法，分别消融。
- [ ] 防止 oracle 错误被模型永久蒸馏。

## 5.4 DeepNash/R-NaD

- [ ] 仅在 PPO+League、GRP 和 NFSP 都有可靠基线后立项。
- [ ] 先在缩小牌池/牌组和短程环境验证更新公式与收敛诊断。
- [ ] 单独评估额外网络、正则项、计算量和实现风险。
- [ ] 未通过小规模合成博弈及 SWB smoke 前，不运行正式 scaling。

算法晋级标准：相对 PPO+League 基线，在至少 3 个 seed 上改善固定 gauntlet 的
稳健聚合指标，且安全性、吞吐和最差职业格没有不可接受退化。

---

# 阶段 6：人类数据与 SWB Vision 并行支线

## 6.1 先验证数据价值

- [ ] 扩充通用 tactical replay schema，覆盖资源保留、优势交换、进化、斩杀、
  解场、费用规划和信息隐藏。
- [ ] 先人工整理 100 个高质量决策案例，而不是立即开发完整视频识别。
- [ ] 每个案例保存来源版本、局面、合法动作、高手偏好、可接受备选和理由。
- [ ] 使用独立人类留出集评估动作 top-1/top-k 和 preference margin。
- [ ] 小规模行为克隆/辅助排序实验确认数据能改善模型，再扩大数据管线。

## 6.2 SWB Vision 立项门

- [ ] 明确视频 → 卡牌/区域/资源 → 结构化引擎状态的字段和置信度协议。
- [ ] 建立人工复核界面；低置信度状态不得静默进入训练集。
- [ ] 跨版本卡牌 ID、规则快照和客户端 UI 变化可追溯。
- [ ] 只有人工数据实验显示正收益，且样本获取成为主要瓶颈时，才投入完整 Vision。

长期目标：用跨版本优质人类对局学习优势交换、资源保留和规划等通用表征，再用
当期规则和牌池的自博弈完成适应；人类数据不替代当前版本的自博弈与冻结评估。

---

# Git、报告与完成定义

- [ ] 稳定基线、League 2.0、GRP、NFSP、Oracle、R-NaD 使用独立实验分支。
- [ ] 每个阶段先提交实验合同，再提交实现，再提交结果；不得把合同和结果写在
  同一个事后提交里。
- [ ] Git 只保存精简、机器可读、可复核的总结；原始逐局 JSON 和 checkpoint
  留在本地/对象存储，并在总结中记录 SHA-256。
- [ ] 每个代码阶段运行完整测试和 compileall；涉及引擎/动作/Observation 时再
  运行仓库规定的 deterministic self-play 和 mixed-match smoke。
- [ ] 每个实验报告明确区分：训练完成、评估完成、晋级、停止和失败。
- [ ] 最终 README 只引用已合并、可复核的报告，不把进行中任务写成完成事实。

下一项：冻结阶段 2.1 gauntlet v1 的模型、checkpoint 哈希、7x7 对局、先后手和
最终评估 seed；先完成 G0/G1/G2 的绝对强度矩阵，再补确定性规则 bot 锚点。
