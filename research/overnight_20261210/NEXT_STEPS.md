# 接下来优先做什么

## 1. 确定公平对战的观测合同

把修正后的规则和玩家视角作为下一轮的共同起点。保留两个版本号，一个标识引擎结算，一个标识玩家可以看到的内容和打包格式。把温泉度假猴、秘密融合、斯卡雷特计数、超过 40 张的牌库和巴别隆城阶段保留为固定回归。在客户端补齐两份配对录像，一份针对满手爆牌，一份针对双方换牌确认前后。实战录像决定是否默认启用 v9 的两字节换牌张数。规范应标明普通对战、训练房、观战的不同权限。[视角规格](OBSERVATION_SPEC.md) · [已验收的 v9.1 累积补丁及哈希](engine/pov-v91/manifest.json) · [旧输入与新输入对照](raw/redraw-count-after.json)

每当加入一个导出、搜索、教师或轨迹接口，都在相同的玩家历史上同时检验整份输入、动作掩码和候选语义。现有 1,240 对普通对局与 8 对秘密融合可以捕捉录入顺序、物理手牌槽和部分墓场身份泄露。对于未观察到的牌库及起手，保持未知。客户端约定改变时，重新判定哪些历史仍可配对。[正常局导出](raw/live-export-history-after.json) · [更强爆牌披露的敏感性](raw/burn-visibility-sensitivity.json)

## 2. 用同一套冻结评测决定下一个模型

继续以 620 万参数 Small、显式历史、候选动作来源与目标评分为参照。保存 1M、4M、6M、8M、10M 全部冻结对手。主要汇报相同牌组和机会种子换边的直接得分、完整斩杀完成率、训练外构筑表现，同时公布截断率和单位 CU 的提升。既有 10M 在此前的 v4b 上训练。迁到修订规则时，先在新引擎用旧权重重新建立零训练基线，再与同初始化的后续训练比。独立训练种子与配对对局的不确定性分开报告。[10M 最高分评测](raw/scale-10m-vs-parent.json) · [按分布采样评测](raw/deployment-small-10m-vs-1m-t1.json) · [晚段相邻检查点](late_curve_arena.py)

公开字段可以是规则所必需的，模型是否会用、是否能提高整局胜率，仍要分别验收。专用时钟读出在 768 个受控窗口中改善四步斩杀，却令普通对控场得分由 79.91% 降到 32.59%。新的读出须同时通过既有反例、独立普通对局和其他职业的评测；使用实际终局评估稀有战术监督在正常分布上的代价。[真实决策价值](raw/public-clock-out-of-sample.json) · [自由出招](raw/board-clock-learned-decisions.json) · [普通换边](raw/board-clock-transfer.json)

## 3. 分开处理公开历史和未知手牌

对公开且会重复读取的规则状态维护递推统计，包括同名对象的各自配方、主战者效果到期、死亡身份和场上阶段。对随机摸牌、对手暗手和未知构筑学习条件分布。米乌的可达牌序中，交换整段余牌后仍有本回合无法完成的路线；训练时可给动作标注条件胜率。后验目标要加入不同构筑和换牌行为，包括原训练池未出现的组合。每轮分别报告校准误差和整局策略表现。[可达余序](raw/topdeck-full-tail.json) · [构筑外手牌预测](raw/hand-forecast.json) · [换牌行为对后验的影响](raw/redraw-count-prediction.json)

## 4. 再决定训练多少步和买多少算力

先做固定预算的多种子学习曲线，记录环境决策、学习方有多个候选的决策、完成对局和实际 Adam 次数。10M 对 6M 的换边差已可检测，10M 对 8M 的区间仍跨 50%。对融合菜单的干预会改变轨迹和优化，即使能减少冻结策略的重复命令，也要先确认在多个训练种子中保持能力。用预登记的换边结果决定是否投入下一档经验量。[融合干预的两次训练](raw/replicated-arenas.json) · [同一状态下部署的效果](raw/fusion-cycle-heldout.json) · [学习曲线](learning-curves.png)

硬件比较使用同一份已验收的 Small 或 Base、同一 PPO 配置，并列稳态吞吐与包含准备、导出、失败和评测的实际每百万决策费用。现有 T4 数据可作起点。待训练收益可复现且付费会话的最坏扣费能控制，再测高档 GPU。Apple 迁移保留为真机验证任务，优先原生 PyO3 导入、小规模 MPS 推理、优化步与恢复，再测整环吞吐。[性能原始记录](BENCHMARKS.json) · [实际扣费](CU_LEDGER.json) · [ARM64 代码生成检查](raw/apple-arm64-object.json)

### 已取得的迁移依据

普通局面约束已在一组固定控场对手上避免了此前的严重退化。当前可见时钟读出在定向窗口中完成 448/768 次斩杀，对照遮挡组为 74/768；在 448 局普通比赛里，与父模型的配对差为 +1.23 个百分点（−0.56 至 +3.01）。下一轮可从这一份保留的权重开始，使用未见构筑及更多冻结对手复核。若规则能精确给出公开计数，首先直接监督该规则分布；对未知手牌仍保留条件预测和对手行为外推两类评估。[约束读出权重](raw/clock-rehearsal-visible.weights.pt) · [普通比赛](raw/clock-rehearsal-transfer.json) · [规则读出](raw/recurrent-rule-results.json)

### 按已有吞吐估算时间与 CU

以 T4 实际恢复阶段完整 PPO 985.6 环境决策/秒、账单每百万新增决策约 0.373 CU 估算，三个独立种子各 10M 共需约 8.5 个单 T4 训练小时、11.2 CU。若从本次 10,002,432 接至 100M，新增约 90M，需约 25.4 小时、33.6 CU；接至 1B 则约 279 小时、369 CU。留出评测、新规则迁移、重启准备及新模型规模可能改变实扣。原恢复阶段仅 75.9% 的环境步是学习方实际有多个候选可选的决定，规划时应同时记录该计数。[训练阶段](raw/swb-research-1209-170728/results/scale-learn/summary.json) · [账单](raw/swb-research-1209-170728/released.json)

### 可直接复用的检查点

新规则训练可从 [Small 10M 完整检查点](raw/swb-research-1209-170728/results/scale-learn/update-0001221.pt) 继承网络权重。训练器的 `--initialize-base` 在新规则上开新牌局，重新建立优化器及对手池；`--resume` 延续相同规则的优化器及在途局面。修订引擎和原检查点的在途局面有一个已不合法的攻击，因此后续长跑推荐使用前一种方式。保留原权重和 v4b 输入的 CPU 验证训练已经完成，产物可直接从其第 3 次 PPO 更新恢复。计数上应区分继承的 10,002,432 决策与新规则上新增的 384 决策。[原版恢复](raw/resume-10m-training.json) · [新规则训练与检查点](raw/migration-10m-v9-qualification.json)

### 从当前工作区复现新规则迁移

在 PowerShell 7 进入研究目录，指定已经验收的原生引擎。以下命令从保留的 10M 网络开 16 个新局，完成两个 PPO 更新并保存检查点。脚本使用本机已配置的 Python 3.12 和依赖目录。这个小规模 CPU 配置与迁移验收一致；正式算力比较另用 512 环境的统一配置。输出使用新目录名，以保留已有实验。

```powershell
Set-Location -LiteralPath 'D:\SWB project\research\overnight_20261210'
$env:SWB_CORE_ROOT = (Resolve-Path 'raw/pov91-runtime').Path
$parentCheckpoint = (Resolve-Path 'raw/swb-research-1209-170728/results/scale-learn/update-0001221.pt').Path
$newRun = Join-Path 'raw' ('warm-start-' + [Guid]::NewGuid().ToString('N'))
./run_local.ps1 train.py --out $newRun --initialize-base $parentCheckpoint --size small --deck-view remaining --history 24 --device cpu --precision fp32 --envs 16 --horizon 8 --epochs 2 --minibatch 32 --threads 2 --torch-threads 2 --seed 283973 --opponent-fraction 0.25 --history-pool 2 --snapshot-every 2 --warmup 0 --deterministic --checkpoint --updates 2 --save-every 2
```

相同的新规则和模型配置可用 `--resume` 读取新目录里的 `update-0000002.pt`，从下一个更新开始。开启额外的可见时钟输入属于新的观测实验，沿用上面的共同父权重和独立对手评测，并保留屏蔽输入的同参数对照。[实际执行的连续／中断双路线](qualify_warm_start.py) · [v9.1 上实际完成的校验结果](raw/migration-10m-v91-qualification.json)

### 下一轮需要多少评测对局

用已完成的 10M 对 8M 的 448 局估计，固定牌组、固定权重时的标准误差约为 1.67 个百分点。若主要目标是检出真实的 2 个百分点差异，以双侧 5% 显著性、80% 统计功效作近似规划，每个无序对阵需 45 个新机会，双方换边，共 **2,520 局**。检出 3 个百分点约需 1,120 局，5 个百分点约需 448 局。只要求 95% 区间半宽约 2 个百分点，则约需 1,232 局。开局内两座位必须一起统计；估算只针对这两个冻结模型和这七套牌。新增训练种子、未见构筑和客户端规则合同各自需要独立验证。[方差、计算式、最坏方差下的敏感性](raw/arena-precision.json) · [原始 448 局](raw/late-small-10m-vs-8m.json)

### 在等经验量下选择模型

Tiny 与 Small 各训练 8,126,464 个环境决策后，Small 在两套独立的 224 局协议中胜过 Tiny。双方取最高分时得分 55.13%（50.45% 至 59.60%），双方采样时 56.47%（52.23% 至 60.71%）。这是两条实际训练配置的比较。Tiny 的 PPO 使用 128 minibatch、BF16，累积 126,976 次 AdamW；Small 为 512 minibatch、FP16，累积 31,744 次。下一轮优先保留 Small 参照，同时以相同优化批量、精度和总预算复核架构大小的作用。[对局与经验坐标](raw/matched-scale-results.json) · [优化器和牌局实际工作量](raw/matched-scale-budgets.json)
