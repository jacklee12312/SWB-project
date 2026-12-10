# SWB 自主强化学习研究报告

最终核查，北京时间 2026-12-10 08:29。

## 先看结果

- 账户从 199.936 CU 到 186.478 CU，实扣 13.458 CU。最近账户读数为 0 个活动实例、0.00 CU/小时；准备、失败、训练、导出及评测均计算在内。[账户流水](CU_LEDGER.json)
- Small 的 7 层、宽 256、4 头实体 Transformer 共 6,204,930 参数，保留最近 24 个事件，完成 10,002,432 个累计决策。T4 恢复阶段的完整 PPO 为 985.6 决策/秒、10.63 局/秒，账户实扣折合每百万新增决策 0.373 CU。环境执行只占该阶段约 2.5%，PPO 更新约占 74.9%。20,928,322 参数 Base 的 T4 FP16 短测为 460.8 决策/秒，稳态折合 0.796 CU/百万。[Small 权重与训练](raw/swb-research-1209-170728/results/scale-learn/summary.json) · [Base 计时](raw/swb-research-1209-142453/results/base-fp16-128/summary.json) · [扣费口径](BENCHMARKS.json)
- 10M 对原 1M 父模型的换边得分为双方取最高分时 65.6%（224 局，95% 区间 61.6%–69.6%），双方从策略分布采样时 61.6%（224 局，95% 区间 57.4%–65.9%）。两个协议各自使用固定开局，独立训练种子的方差仍未估计。[最高分](raw/scale-10m-vs-parent.json) · [采样](raw/deployment-small-10m-vs-1m-t1.json)
- 两条实际训练路线在相同 8,126,464 决策直接对战。6.20M 参数 Small 对 400,610 参数 Tiny 实体 Transformer 的得分，最高分选择为 55.1%（50.4%–59.6%），双边采样为 56.5%（52.2%–60.7%），各 224 局。两者训练批量、输入与精度有差异。[直接对战](raw/matched-scale-results.json)
- 当前可复核的玩家视角以完整可见历史为规范。训练投影 v8 保留每个场上对象的公开阶段；可选 v9 加入双方确认后的换牌张数，共 3,174 字节。通过 66 项 Rust、76 项原生 Python、15 项训练回归，156 张／270 场景／732 次卡牌执行，另含 1,176 对隐藏世界和 1,001 局／94,521 步双入口一致性。10M 权重在较早冻结的 v4b 训练。[观测规格](OBSERVATION_SPEC.md) · [此次验收](raw/pov91-validation.json)
- 同一玩家视角下，旧观测还能通过一个阶段字节识别对手打开了秘密融合菜单，8/8 对可区分；修订后为 0/8。在同样的反例里，按引擎命令数截断历史仍会泄露对手进行了私密操作，必须按玩家实际收到的事件推进。[真实开局](raw/pov91-private-menu.json)
- 从不同随机权重开始的 Small 在修订规则上独立训练 1,048,576 决策。对同一固定控场对手，每个检查点 224 局，[种子 647](raw/seed-replica-647-board-change.json) 从 0.0% 到 67.0%，[种子 983](raw/seed-replica-983-board-change.json) 从 0.0% 到 72.1%。
- 搜索与界面的旧 live_view 会区分 593/1,240 对原本相同的玩家视角，以及 8/8 对秘密融合。修正后这两批降至 0/1,240 与 0/8。普通训练使用独立打包输入。[修订前](raw/live-export-history-before.json) · [修订后](raw/live-export-history-after.json) · [两类秘密融合](raw/live-export-after.json)
- 在原引擎，10M 检查点全部 512 个在途环境精确恢复。修订规则上只有 170 个最终输入完全相同，一次露莉亚死亡使原攻击槽失效。已验证新规则从相同的 10M 权重重新开局，经过 384 个真实决策后可在新规则上精确断点续训。[旧局迁移对照](raw/resume-10m-migration.json) · [新规则训练收据](raw/migration-10m-v9-qualification.json)
- 在真实复苏(2)出牌机会，1,735 个留出样本的身份预测交叉熵，最近 24 事件 GRU 为 1.1511，整局公开死亡流 GRU 为 0.1403，公开计数无循环网络为 0.1402。游戏规则直接读取公开计数得到的 0.1063 等于该目标固有熵。[完整对照](raw/recurrent-rule-results.json)
- 在 768 个独立战术窗口里，加入普通局面策略约束后，阶段遮挡组完成 74 次当回合斩杀，可见组完成 448 次。各自用真实普通对局核查迁移；对固定控场，父模型 82.25%，可见组 83.48%（差的 95% 区间 -0.56 至 +3.01 个百分点）。[战术](raw/clock-rehearsal-results.json) · [普通对局](raw/clock-rehearsal-transfer.json)
- 106 条既有命令完全相同的米乌实战中，原种子的四步斩杀依赖中途抽到斯卡雷特。将 18 张余牌按身份张数加权、每种身份取一条可达续序，玩家当时四步内最优只能赢 2/18。这类真正未知的下一抽应进入胜率标签，行动者只能读取自己掌握的信息。[逐世界及逐动作的精确值](raw/topdeck-information-game.json)
- 公开阶段还能改变取胜打法。在巴别隆城与奏绝的独唱的配对残局，冻结四步规划器后每种观测执行 4,096 个新随机分支，本回合斩杀率 v7 为 48.49%，v8 为 75.00%。这是特定残局里的决策价值，原七套牌自然轨迹中该阶段很少出现。[全合法首着](raw/public-clock-all-actions.json) · [留出随机流](raw/public-clock-out-of-sample.json) · [自然出现率](raw/babelon-observability.json)
- 创造物融合原先会跳过一份必需材料，6 个原始牌表的正常起手均已复现和修正。v7 给每张己方手牌保存当前形态亲自投入的材料；在两张同名 α 的战术中，旧输入无法识别哪张能在本回合斩杀。[规则修复](raw/rules65-validation.json) · [四条实际续着](raw/rules65-payoff.json)
- 换牌张数帮助推测对手留了什么。即便对手特意只留低费随从，实际早期选牌后打到终局，可见组对遮挡组的得分差仍为 -0.20 个百分点（95% 区间 -1.09 至 +0.65）。[手牌预测](raw/redraw-count-prediction.json) · [终局对照](raw/redraw-response-results.json)

| 相同经验量的正式对照 | 可见或学习组对控制组的直接换边得分 |
|---|---:|
| [公开死亡记忆](raw/swb-research-1209-183730/results/memory-visible-vs-masked.json) | 47.1%（448 局，95% 区间 43.9%–50.3%） |
| [场上位置，种子 113](raw/swb-research-1209-194509/results/order-113-visible-vs-masked.json) | 51.1%（448 局，95% 区间 47.7%–54.5%） |
| [场上位置，种子 229](raw/swb-research-1209-194509/results/order-229-visible-vs-masked.json) | 50.0%（448 局，95% 区间 46.8%–53.2%） |
| [领袖效果时限](raw/swb-research-1209-210120/results/leader-visible-vs-masked.json) | 49.8%（448 局，95% 区间 46.4%–53.5%） |
| [牌表辅助头](raw/swb-research-1209-224030/results/belief-learned-vs-control.json) | 52.1%（448 局，95% 区间 48.9%–55.5%） |

![公开历史的规则预测、定向斩杀和普通终局三个留出检验](observation-results.png)

## 1. 已完成的工程

在独立研究分支中实现了玩家视角原型、无 GRU 的实体 Actor–Critic、双座位 PPO、历史对手和冻结评估。运行时将对手私有手牌与未抽牌序隔离，检查点可恢复模型、优化器、随机数、历史对手分配与在途牌局。核心差异有对应版本的 engine/ 补丁，原始记录在 raw/。

## 2. 新发现的问题

斯卡雷特的同名与多名入场历史会在旧观测上混叠，但实际结算造成不同伤害。旧版超过 40 张的牌堆在排序前截断，未知位置可能影响输入。进一步对整批消失构造了两组牌序，第一版研究观测还会输出被消失卡牌的物理遍历次序。反例见 raw/deck-order-pre.json。

恢复训练时，重建冻结网络会推进 CPU 随机数状态。修正顺序后，连续与断点 CPU 对照的最终权重最大差为 0，环境摘要、优化步数和 RNG 相同。见 raw/resume-equality.json。

## 3. 对已有假设的检验

旧 403,425 参数 MLP 在本机此次短测为 6567.7 决策/秒，原有六种子中位数为 7,170.2。历史 Python 模型约 157.88 的计数包含单学习方决策，旧 T4 的 21,820.88 来自轻模型完整 PPO 短测。架构、视角、并行和采样定义均有差异。

## 4. Observation

第一层建模玩家能够接收的有序信息，第二层编码为固定宽度的投影。七副牌的 98 种初始牌在展开监听器、模式与命名领袖效果后，可静态追踪到 132 种。初扫 125 种漏掉了七种显式关联卡。沉溺的实验体在第四与第五次既有入场后打出，旧输入相同，实际入场分别成为 2/2 与 5/5。v4b 保留旧查询编号并新增监听器查询。牌堆知识按披露事件递推，196 局、23,800 次定向检查与审计真值一致。规则级充分性与官方客户端披露仍有待覆盖。详见 OBSERVATION_SPEC.md。

| 两个局面的关系 | 实际例子 | 对学习器的要求 |
|---|---|---|
| 玩家收到的完整公开和私有信息相同 | 在 50,000 个正常开局中，1,969 组相同的巫师信息里出现了对手有佐伊和没有佐伊两种结果 | 用条件概率表达未知手牌。[开局样本](raw/opening-info-50k.json) |
| 玩家可区分，训练投影相同 | 旧公开死亡被截断，混沌诅咒的当回合斩杀值变化；佐伊的免疫到期与否也曾产生完整 v5 碰撞 | 对规则需要读取的公开事实维护可递推统计。[复苏](raw/value-collision.json) · [免疫](raw/zoe-v6-constructed.json) |
| 训练输入可区分，网络把两者合并 | 两个谢幕曲随从交换顺序，手里留下不同牌，原网络的全局价值和相关动作分数对位置交换保持不变 | 把影响结算的场上次序交给实体表示。[置换实验](raw/board-order-frozen.json) |

## 5. 模型

Tiny 为 400,610 参数，宽 96、两层四头。Small 为 6,204,930 参数，宽 256、七层四头。Base 为 20,928,322 参数，宽 448、八层七头。每个候选动作按来源、目标、类别与当前玩家上下文评分；共享价值头只看玩家信息。训练基线最多读 24 个显式事件。

## 6. 吞吐与策略能力

| 运行及原始记录 | 参数 | 完整决策/s | Rollout 决策/s | 局/s | 优化步/s | 计时决策 | 稳态 CU/百万 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [amp-trainer-resume](raw/amp-trainer-resume/summary.json) | 6,204,930 | 2.8 | 15.4 | 0.00 | 0.71 | 80 | 本地 |
| [board-clock-speed-1031-base](raw/board-clock-speed-1031-base/summary.json) | 6,204,930 | 118.2 | 370.0 | 0.62 | 1.85 | 3,072 | 本地 |
| [board-clock-speed-1031-visible](raw/board-clock-speed-1031-visible/summary.json) | 6,210,082 | 135.6 | 513.4 | 0.75 | 2.12 | 3,072 | 本地 |
| [board-clock-speed-1247-base](raw/board-clock-speed-1247-base/summary.json) | 6,204,930 | 181.8 | 751.9 | 1.30 | 2.84 | 3,072 | 本地 |
| [board-clock-speed-1247-visible](raw/board-clock-speed-1247-visible/summary.json) | 6,210,082 | 143.3 | 610.4 | 0.93 | 2.24 | 3,072 | 本地 |
| [board-clock-speed-841-base](raw/board-clock-speed-841-base/summary.json) | 6,204,930 | 165.5 | 758.4 | 0.81 | 2.59 | 3,072 | 本地 |
| [board-clock-speed-841-visible](raw/board-clock-speed-841-visible/summary.json) | 6,210,082 | 149.2 | 634.3 | 0.83 | 2.33 | 3,072 | 本地 |
| [board-clock-speed-947-base](raw/board-clock-speed-947-base/summary.json) | 6,204,930 | 158.5 | 733.9 | 0.67 | 2.48 | 3,072 | 本地 |
| [board-clock-speed-947-visible](raw/board-clock-speed-947-visible/summary.json) | 6,210,082 | 140.3 | 592.2 | 0.55 | 2.19 | 3,072 | 本地 |
| [choice-opportunity-fp32-cpu](raw/choice-opportunity-fp32-cpu/summary.json) | 400,610 | 44.2 | 252.1 | 0.36 | 0.69 | 5,120 | 本地 |
| [choice-opportunity-tiny](raw/choice-opportunity-tiny/summary.json) | 400,610 | 2.2 | 13.5 | 0.03 | 0.03 | 2,048 | 本地 |
| [clock-ppo-command](raw/clock-ppo-command/summary.json) | 6,204,930 | 126.1 | 329.1 | 1.48 | 1.97 | 393,216 | 本地 |
| [clock-ppo-turn](raw/clock-ppo-turn/summary.json) | 6,204,930 | 126.8 | 344.9 | 1.60 | 1.98 | 393,216 | 本地 |
| [current-batch-1531-none](raw/current-batch-1531-none/summary.json) | 6,204,930 | 431.4 | 2551.4 | 0.66 | 1.69 | 16,384 | 本地 |
| [current-batch-1531-visible](raw/current-batch-1531-visible/summary.json) | 6,210,082 | 418.2 | 2497.1 | 0.64 | 1.63 | 16,384 | 本地 |
| [current-batch-2203-none](raw/current-batch-2203-none/summary.json) | 6,204,930 | 432.5 | 2589.6 | 0.66 | 1.69 | 16,384 | 本地 |
| [current-batch-2203-visible](raw/current-batch-2203-visible/summary.json) | 6,210,082 | 423.3 | 2548.5 | 0.62 | 1.65 | 16,384 | 本地 |
| [fusion-ppo-191-control](raw/fusion-ppo-191-control/summary.json) | 6,204,930 | 133.7 | 378.1 | 1.63 | 2.09 | 262,144 | 本地 |
| [fusion-ppo-191-guarded](raw/fusion-ppo-191-guarded/summary.json) | 6,204,930 | 130.8 | 367.2 | 1.70 | 2.04 | 262,144 | 本地 |
| [fusion-ppo-307-control](raw/fusion-ppo-307-control/summary.json) | 6,204,930 | 133.7 | 384.6 | 1.61 | 2.09 | 262,144 | 本地 |
| [fusion-ppo-307-guarded](raw/fusion-ppo-307-guarded/summary.json) | 6,204,930 | 125.8 | 351.4 | 1.64 | 1.97 | 262,144 | 本地 |
| [fusion-ppo-preflight](raw/fusion-ppo-preflight/summary.json) | 6,204,930 | 174.3 | 793.9 | 0.09 | 2.72 | 2,048 | 本地 |
| [leader-integrated-resume](raw/leader-integrated-resume/summary.json) | 421,339 | 33.3 | 90.4 | 0.00 | 2.08 | 128 | 本地 |
| [migration-10m-v9-fresh](raw/migration-10m-v9-fresh/summary.json) | 6,204,930 | 4.1 | 23.2 | 0.00 | 0.25 | 256 | 本地 |
| [migration-10m-v9-resumed](raw/migration-10m-v9-resumed/summary.json) | 6,204,930 | 3.9 | 22.6 | 0.00 | 0.24 | 128 | 本地 |
| [migration-10m-v91-fresh](raw/migration-10m-v91-fresh/summary.json) | 6,204,930 | 3.3 | 19.3 | 0.00 | 0.20 | 256 | 本地 |
| [migration-10m-v91-resumed](raw/migration-10m-v91-resumed/summary.json) | 6,204,930 | 3.8 | 21.3 | 0.00 | 0.24 | 128 | 本地 |
| [ordered-board-resume](raw/ordered-board-resume/summary.json) | 401,090 | 40.5 | 112.8 | 0.00 | 2.53 | 32 | 本地 |
| [small-t4-to-3050](raw/small-t4-to-3050/summary.json) | 6,204,930 | 218.3 | 661.9 | 2.35 | 0.85 | 8,192 | 本地 |
| [small3050-bf16](raw/small3050-bf16/summary.json) | 6,204,930 | 94.1 | 496.2 | 0.00 | 5.88 | 768 | 本地 |
| [base-128](raw/swb-research-1209-124559/results/base-128/summary.json) | 20,928,322 | 111.7 | 701.5 | 1.31 | 1.75 | 12,288 | 3.282 |
| [small-128](raw/swb-research-1209-124559/results/small-128/summary.json) | 6,204,930 | 315.3 | 1900.5 | 3.46 | 4.93 | 16,384 | 1.163 |
| [small-256](raw/swb-research-1209-124559/results/small-256/summary.json) | 6,204,930 | 313.2 | 1937.5 | 3.39 | 2.45 | 24,576 | 1.171 |
| [small-h0](raw/swb-research-1209-124559/results/small-h0/summary.json) | 6,204,930 | 440.7 | 2654.2 | 4.41 | 6.89 | 12,288 | 0.832 |
| [learn](raw/swb-research-1209-131759/results/learn/summary.json) | 6,204,930 | 264.3 | 1285.1 | 3.54 | 4.13 | 915,456 | 1.387 |
| [base-fp16-128](raw/swb-research-1209-142453/results/base-fp16-128/summary.json) | 20,928,322 | 460.8 | 2902.6 | 4.78 | 7.20 | 8,192 | 0.796 |
| [small-fp16-1024](raw/swb-research-1209-142453/results/small-fp16-1024/summary.json) | 6,204,930 | 1165.5 | 6501.6 | 12.06 | 4.55 | 65,536 | 0.315 |
| [small-fp16-128](raw/swb-research-1209-142453/results/small-fp16-128/summary.json) | 6,204,930 | 908.9 | 4884.2 | 8.43 | 14.20 | 8,192 | 0.403 |
| [small-fp16-128-fused](raw/swb-research-1209-142453/results/small-fp16-128-fused/summary.json) | 6,204,930 | 932.1 | 5123.8 | 9.33 | 14.56 | 8,192 | 0.393 |
| [small-fp16-128-mb512](raw/swb-research-1209-142453/results/small-fp16-128-mb512/summary.json) | 6,204,930 | 1076.2 | 4489.8 | 8.67 | 4.20 | 8,192 | 0.341 |
| [small-fp16-256](raw/swb-research-1209-142453/results/small-fp16-256/summary.json) | 6,204,930 | 1111.8 | 5853.3 | 10.45 | 8.69 | 16,384 | 0.330 |
| [small-fp16-512](raw/swb-research-1209-142453/results/small-fp16-512/summary.json) | 6,204,930 | 1188.1 | 6576.5 | 13.42 | 4.64 | 32,768 | 0.309 |
| [small-fp32-128](raw/swb-research-1209-142453/results/small-fp32-128/summary.json) | 6,204,930 | 387.4 | 2398.5 | 3.74 | 6.05 | 8,192 | 0.946 |
| [horizon-32](raw/swb-research-1209-143502/results/horizon-32/summary.json) | 6,204,930 | 941.1 | 5397.8 | 11.95 | 14.71 | 8,192 | 0.390 |
| [horizon-8](raw/swb-research-1209-143502/results/horizon-8/summary.json) | 6,204,930 | 916.3 | 4778.9 | 6.71 | 14.32 | 8,192 | 0.400 |
| [study-initial](raw/swb-research-1209-143502/results/study-initial/summary.json) | 6,204,930 | 1110.1 | 5937.2 | 15.47 | 4.34 | 1,032,192 | 0.330 |
| [study-profile-128](raw/swb-research-1209-143502/results/study-profile-128/summary.json) | 6,204,930 | 907.3 | 4892.7 | 8.31 | 14.18 | 8,192 | 0.404 |
| [study-profile-256](raw/swb-research-1209-143502/results/study-profile-256/summary.json) | 6,204,930 | 1131.0 | 6347.1 | 11.46 | 8.84 | 16,384 | 0.324 |
| [study-profile-512](raw/swb-research-1209-143502/results/study-profile-512/summary.json) | 6,204,930 | 1206.4 | 6602.1 | 13.03 | 4.71 | 32,768 | 0.304 |
| [study-remaining](raw/swb-research-1209-143502/results/study-remaining/summary.json) | 6,204,930 | 1100.4 | 5857.4 | 14.60 | 4.30 | 1,032,192 | 0.333 |
| [memory-profile-masked](raw/swb-research-1209-163811/results/memory-profile-masked/summary.json) | 6,254,723 | 673.3 | 4601.7 | 6.08 | 10.52 | 8,192 | 0.545 |
| [memory-profile-visible](raw/swb-research-1209-163811/results/memory-profile-visible/summary.json) | 6,254,723 | 675.7 | 4541.5 | 6.43 | 10.56 | 8,192 | 0.543 |
| [scale-learn](raw/swb-research-1209-170728/results/scale-learn/summary.json) | 6,204,930 | 985.6 | 3920.5 | 10.63 | 3.85 | 4,481,024 | 0.372 |
| [memory-masked](raw/swb-research-1209-183730/results/memory-masked/summary.json) | 6,254,723 | 631.9 | 3480.0 | 8.65 | 9.87 | 1,044,480 | 0.580 |
| [memory-profile-masked](raw/swb-research-1209-183730/results/memory-profile-masked/summary.json) | 6,254,723 | 667.1 | 4433.6 | 6.19 | 10.42 | 8,192 | 0.550 |
| [memory-profile-visible](raw/swb-research-1209-183730/results/memory-profile-visible/summary.json) | 6,254,723 | 675.3 | 4462.2 | 6.27 | 10.55 | 8,192 | 0.543 |
| [memory-visible](raw/swb-research-1209-183730/results/memory-visible/summary.json) | 6,254,723 | 630.6 | 3446.3 | 8.64 | 9.85 | 1,044,480 | 0.581 |
| [order-113-masked](raw/swb-research-1209-194509/results/order-113-masked/summary.json) | 6,206,210 | 1095.7 | 5895.3 | 15.66 | 4.28 | 1,032,192 | 0.335 |
| [order-113-visible](raw/swb-research-1209-194509/results/order-113-visible/summary.json) | 6,206,210 | 1092.5 | 5895.5 | 15.38 | 4.27 | 1,032,192 | 0.336 |
| [order-229-masked](raw/swb-research-1209-194509/results/order-229-masked/summary.json) | 6,206,210 | 1092.7 | 5882.8 | 14.88 | 4.27 | 1,032,192 | 0.336 |
| [order-229-visible](raw/swb-research-1209-194509/results/order-229-visible/summary.json) | 6,206,210 | 1092.6 | 5899.7 | 14.46 | 4.27 | 1,032,192 | 0.336 |
| [leader-masked](raw/swb-research-1209-210120/results/leader-masked/summary.json) | 6,257,179 | 773.6 | 5637.8 | 10.73 | 3.02 | 2,080,768 | 0.474 |
| [leader-profile-masked](raw/swb-research-1209-210120/results/leader-profile-masked/summary.json) | 6,257,179 | 809.7 | 6320.1 | 8.72 | 3.16 | 32,768 | 0.453 |
| [leader-profile-visible](raw/swb-research-1209-210120/results/leader-profile-visible/summary.json) | 6,257,179 | 839.3 | 6555.3 | 8.27 | 3.28 | 32,768 | 0.437 |
| [leader-visible](raw/swb-research-1209-210120/results/leader-visible/summary.json) | 6,257,179 | 772.5 | 5608.8 | 10.24 | 3.02 | 2,080,768 | 0.475 |
| [belief-control](raw/swb-research-1209-224030/results/belief-control/summary.json) | 6,205,187 | 1079.9 | 5822.6 | 11.92 | 4.22 | 1,032,192 | 0.340 |
| [belief-learned](raw/swb-research-1209-224030/results/belief-learned/summary.json) | 6,205,187 | 1083.4 | 5876.3 | 12.30 | 4.23 | 1,032,192 | 0.338 |
| [belief-profile-control](raw/swb-research-1209-224030/results/belief-profile-control/summary.json) | 6,205,187 | 1194.1 | 6881.7 | 14.39 | 4.66 | 32,768 | 0.307 |
| [belief-profile-learned](raw/swb-research-1209-224030/results/belief-profile-learned/summary.json) | 6,205,187 | 1135.6 | 6461.0 | 13.69 | 4.44 | 32,768 | 0.323 |
| [replica-647](raw/swb-research-1209-232350/results/replica-647/summary.json) | 6,204,930 | 1074.4 | 5886.5 | 14.78 | 4.20 | 1,032,192 | 0.341 |
| [replica-983](raw/swb-research-1209-232350/results/replica-983/summary.json) | 6,204,930 | 1070.8 | 5887.9 | 14.28 | 4.18 | 1,032,192 | 0.342 |
| [target-role-ppo](raw/target-role-ppo/summary.json) | 421,819 | 33.8 | 90.7 | 0.00 | 2.11 | 64 | 本地 |
| [target-role-ppo-resume](raw/target-role-ppo-resume/summary.json) | 421,819 | 35.1 | 96.7 | 0.00 | 2.19 | 128 | 本地 |
| [tiny-1m-local](raw/tiny-1m-local/summary.json) | 400,610 | 274.9 | 500.3 | 3.87 | 4.30 | 1,046,528 | 本地 |
| [tiny-extended](raw/tiny-extended/summary.json) | 400,610 | 222.3 | 391.9 | 2.77 | 3.47 | 7,176,192 | 本地 |
| [tiny-h0-1m](raw/tiny-h0-1m/summary.json) | 400,610 | 285.4 | 527.4 | 3.82 | 4.46 | 1,046,528 | 本地 |

冻结评估按牌组与种子换边。得分按胜 1、和局或截局 0.5、负 0 计算。区间是该训练种子内按牌组分层的成对重抽样。

| 原始评估 | 胜/和或截/负 | 得分 | 95% 配对区间 | 战术 |
|---|---:|---:|---|---:|
| [belief-control-vs-board](raw/belief-control-vs-board.json) | 173/6/45 | 78.6% | 74.8%–82.1% | 2/4 |
| [belief-learned-vs-board](raw/belief-learned-vs-board.json) | 171/7/46 | 77.9% | 74.1%–81.9% | 2/4 |
| [board-clock-arena-masked](raw/board-clock-arena-masked.json) | 127/0/321 | 28.3% | 25.2%–31.7% | 2/4 |
| [board-clock-arena-parent](raw/board-clock-arena-parent.json) | 355/6/87 | 79.9% | 77.0%–82.8% | 2/4 |
| [board-clock-arena-visible-gated](raw/board-clock-arena-visible-gated.json) | 352/6/90 | 79.2% | 76.3%–82.0% | 2/4 |
| [board-clock-arena-visible](raw/board-clock-arena-visible.json) | 146/0/302 | 32.6% | 29.2%–35.7% | 2/4 |
| [clock-command-vs-board](raw/clock-command-vs-board.json) | 166/4/54 | 75.0% | 71.2%–78.6% | 2/4 |
| [clock-rehearsal-arena-masked](raw/clock-rehearsal-arena-masked.json) | 365/2/81 | 81.7% | 79.1%–84.3% | 2/4 |
| [clock-rehearsal-arena-parent](raw/clock-rehearsal-arena-parent.json) | 362/13/73 | 82.3% | 79.7%–84.8% | 2/4 |
| [clock-rehearsal-arena-visible](raw/clock-rehearsal-arena-visible.json) | 372/4/72 | 83.5% | 80.8%–86.0% | 2/4 |
| [clock-rehearsal-neural-parent-Small-10M](raw/clock-rehearsal-neural-parent-Small-10M.json) | 104/16/104 | 50.0% | 50.0%–50.0% | 2/4 |
| [clock-rehearsal-neural-parent-Small-1M](raw/clock-rehearsal-neural-parent-Small-1M.json) | 138/6/80 | 62.9% | 58.9%–67.0% | 2/4 |
| [clock-rehearsal-neural-visible-Small-10M](raw/clock-rehearsal-neural-visible-Small-10M.json) | 105/13/106 | 49.8% | 47.3%–52.5% | 2/4 |
| [clock-rehearsal-neural-visible-Small-1M](raw/clock-rehearsal-neural-visible-Small-1M.json) | 140/4/80 | 63.4% | 59.6%–67.4% | 2/4 |
| [clock-turn-vs-board](raw/clock-turn-vs-board.json) | 160/4/60 | 72.3% | 68.1%–76.3% | 4/4 |
| [clock-turn-vs-command](raw/clock-turn-vs-command.json) | 208/15/225 | 48.1% | 44.9%–51.5% | 4/4 |
| [deployment-small-10m-t0](raw/deployment-small-10m-t0.json) | 177/4/43 | 79.9% | 76.3%–83.7% | 2/4 |
| [deployment-small-10m-t1](raw/deployment-small-10m-t1.json) | 169/3/52 | 76.1% | 72.3%–79.9% | 2/4 |
| [deployment-small-10m-vs-1m-t1](raw/deployment-small-10m-vs-1m-t1.json) | 136/4/84 | 61.6% | 57.4%–65.9% | 2/4 |
| [deployment-small-1m-t0](raw/deployment-small-1m-t0.json) | 154/5/65 | 69.9% | 65.4%–74.1% | 2/4 |
| [deployment-small-1m-t1](raw/deployment-small-1m-t1.json) | 145/0/79 | 64.7% | 60.7%–68.8% | 2/4 |
| [frozen-cache-parity](raw/frozen-cache-parity.json) | 31/1/24 | 56.2% | 未估计 | 2/4 |
| [fusion-ppo-191-control-board](raw/fusion-ppo-191-control-board.json) | 164/5/55 | 74.3% | 70.5%–78.1% | 4/4 |
| [fusion-ppo-191-direct](raw/fusion-ppo-191-direct.json) | 160/11/277 | 36.9% | 33.6%–40.3% | 4/4 |
| [fusion-ppo-191-guarded-board](raw/fusion-ppo-191-guarded-board.json) | 151/1/72 | 67.6% | 62.9%–72.1% | 4/4 |
| [fusion-ppo-307-control-board](raw/fusion-ppo-307-control-board.json) | 160/4/60 | 72.3% | 68.5%–76.1% | 4/4 |
| [fusion-ppo-307-direct](raw/fusion-ppo-307-direct.json) | 237/12/199 | 54.2% | 50.8%–57.5% | 4/4 |
| [fusion-ppo-307-guarded-board](raw/fusion-ppo-307-guarded-board.json) | 173/0/51 | 77.2% | 72.8%–81.7% | 4/4 |
| [independent-strength-647](raw/independent-strength-647.json) | 109/6/109 | 50.0% | 45.8%–54.7% | 4/4 |
| [independent-strength-983](raw/independent-strength-983.json) | 111/2/111 | 50.0% | 46.0%–54.2% | 4/4 |
| [late-small-10m-vs-6m](raw/late-small-10m-vs-6m.json) | 234/21/193 | 54.6% | 51.2%–57.9% | 2/4 |
| [late-small-10m-vs-8m](raw/late-small-10m-vs-8m.json) | 216/22/210 | 50.7% | 47.5%–53.8% | 2/4 |
| [late-small-8m-vs-6m](raw/late-small-8m-vs-6m.json) | 231/23/194 | 54.1% | 51.1%–57.1% | 2/4 |
| [leader-masked-vs-board](raw/leader-masked-vs-board.json) | 156/6/62 | 71.0% | 66.7%–75.0% | 4/4 |
| [leader-masked-vs-face](raw/leader-masked-vs-face.json) | 191/2/31 | 85.7% | 82.4%–89.1% | 4/4 |
| [leader-visible-vs-board](raw/leader-visible-vs-board.json) | 174/0/50 | 77.7% | 74.1%–81.2% | 2/4 |
| [leader-visible-vs-face](raw/leader-visible-vs-face.json) | 197/0/27 | 87.9% | 84.8%–91.1% | 2/4 |
| [matched-scale-1M-greedy](raw/matched-scale-1M-greedy.json) | 118/5/101 | 53.8% | 49.6%–58.3% | 2/4 |
| [matched-scale-1M-sampled](raw/matched-scale-1M-sampled.json) | 115/0/109 | 51.3% | 46.9%–55.8% | 2/4 |
| [matched-scale-6M-greedy](raw/matched-scale-6M-greedy.json) | 114/7/103 | 52.5% | 48.9%–56.2% | 2/4 |
| [matched-scale-6M-sampled](raw/matched-scale-6M-sampled.json) | 110/7/107 | 50.7% | 46.2%–55.1% | 2/4 |
| [matched-scale-8M-greedy](raw/matched-scale-8M-greedy.json) | 119/9/96 | 55.1% | 50.4%–59.6% | 2/4 |
| [matched-scale-8M-sampled](raw/matched-scale-8M-sampled.json) | 122/9/93 | 56.5% | 52.2%–60.7% | 2/4 |
| [order-113-masked-vs-board](raw/order-113-masked-vs-board.json) | 145/7/72 | 66.3% | 62.1%–70.5% | 4/4 |
| [order-113-masked-vs-face](raw/order-113-masked-vs-face.json) | 184/4/36 | 83.0% | 79.2%–87.1% | 4/4 |
| [order-113-visible-vs-board](raw/order-113-visible-vs-board.json) | 157/2/65 | 70.5% | 66.5%–74.3% | 4/4 |
| [order-113-visible-vs-face](raw/order-113-visible-vs-face.json) | 195/2/27 | 87.5% | 83.7%–91.1% | 4/4 |
| [order-229-masked-vs-board](raw/order-229-masked-vs-board.json) | 153/9/62 | 70.3% | 66.5%–74.1% | 2/4 |
| [order-229-masked-vs-face](raw/order-229-masked-vs-face.json) | 190/7/27 | 86.4% | 83.0%–90.0% | 2/4 |
| [order-229-visible-vs-board](raw/order-229-visible-vs-board.json) | 168/0/56 | 75.0% | 71.0%–79.0% | 4/4 |
| [order-229-visible-vs-face](raw/order-229-visible-vs-face.json) | 204/0/20 | 91.1% | 87.9%–93.8% | 4/4 |
| [platform-cpu-remaining-vs-face](raw/platform-cpu-remaining-vs-face.json) | 196/0/28 | 87.5% | 84.4%–90.6% | 2/4 |
| [platform-cpu-remaining-vs-initial-deck](raw/platform-cpu-remaining-vs-initial-deck.json) | 112/6/106 | 51.3% | 46.7%–56.0% | 2/4 |
| [replica-cuda-647-vs-983](raw/replica-cuda-647-vs-983.json) | 104/1/119 | 46.7% | 42.6%–51.1% | 4/4 |
| [replica-cuda-647](raw/replica-cuda-647.json) | 109/6/109 | 50.0% | 45.8%–54.7% | 4/4 |
| [replica-cuda-983](raw/replica-cuda-983.json) | 111/2/111 | 50.0% | 46.0%–54.2% | 4/4 |
| [scale-10m-vs-board](raw/scale-10m-vs-board.json) | 178/8/38 | 81.2% | 77.7%–85.0% | 2/4 |
| [scale-10m-vs-parent](raw/scale-10m-vs-parent.json) | 142/10/72 | 65.6% | 61.6%–69.6% | 2/4 |
| [scale-2m-vs-board](raw/scale-2m-vs-board.json) | 167/1/56 | 74.8% | 71.0%–78.6% | 4/4 |
| [scale-2m-vs-parent](raw/scale-2m-vs-parent.json) | 115/7/102 | 52.9% | 48.7%–57.1% | 4/4 |
| [scale-4m-vs-board](raw/scale-4m-vs-board.json) | 169/2/53 | 75.9% | 71.4%–79.9% | 4/4 |
| [scale-4m-vs-parent](raw/scale-4m-vs-parent.json) | 126/6/92 | 57.6% | 53.8%–61.4% | 4/4 |
| [scale-6m-vs-board](raw/scale-6m-vs-board.json) | 166/4/54 | 75.0% | 71.4%–78.1% | 2/4 |
| [scale-6m-vs-parent](raw/scale-6m-vs-parent.json) | 121/10/93 | 56.2% | 52.0%–60.3% | 2/4 |
| [scale-8m-vs-board](raw/scale-8m-vs-board.json) | 179/2/43 | 80.4% | 76.8%–83.9% | 2/4 |
| [scale-8m-vs-parent](raw/scale-8m-vs-parent.json) | 142/12/70 | 66.1% | 62.1%–70.5% | 2/4 |
| [scale-final-vs-face](raw/scale-final-vs-face.json) | 302/9/25 | 91.2% | 88.7%–93.8% | 2/4 |
| [scale-final-vs-parent](raw/scale-final-vs-parent.json) | 208/15/113 | 64.1% | 60.4%–67.7% | 2/4 |
| [scale-parent-vs-board](raw/scale-parent-vs-board.json) | 163/4/57 | 73.7% | 69.6%–77.5% | 2/4 |
| [seed-replica-647-0-board](raw/seed-replica-647-0-board.json) | 0/0/224 | 0.0% | 0.0%–2.6%（单侧） | 2/4 |
| [seed-replica-647-128-board](raw/seed-replica-647-128-board.json) | 150/0/74 | 67.0% | 62.5%–71.0% | 4/4 |
| [seed-replica-983-0-board](raw/seed-replica-983-0-board.json) | 0/0/224 | 0.0% | 0.0%–2.6%（单侧） | 0/4 |
| [seed-replica-983-128-board](raw/seed-replica-983-128-board.json) | 161/1/62 | 72.1% | 67.6%–76.3% | 4/4 |
| [small-1m-vs-board](raw/small-1m-vs-board.json) | 222/3/111 | 66.5% | 62.6%–70.4% | 4/4 |
| [small-1m-vs-frozen-init](raw/small-1m-vs-frozen-init.json) | 336/0/0 | 100.0% | 98.2%–100.0%（单侧） | 4/4 |
| [small-1m-vs-tiny-1m](raw/small-1m-vs-tiny-1m.json) | 163/0/173 | 48.5% | 44.9%–52.1% | 4/4 |
| [vs-face](raw/swb-research-1209-131759/results/vs-face.json) | 172/0/52 | 76.8% | 72.3%–81.2% | 4/4 |
| [initial-deck-vs-face](raw/swb-research-1209-143502/results/initial-deck-vs-face.json) | 187/3/34 | 84.2% | 80.6%–87.7% | 4/4 |
| [remaining-vs-face](raw/swb-research-1209-143502/results/remaining-vs-face.json) | 196/0/28 | 87.5% | 84.4%–90.6% | 2/4 |
| [remaining-vs-initial-deck](raw/swb-research-1209-143502/results/remaining-vs-initial-deck.json) | 112/6/106 | 51.3% | 46.7%–56.0% | 2/4 |
| [scale-final-vs-recovery-checkpoint](raw/swb-research-1209-170728/results/scale-final-vs-recovery-checkpoint.json) | 172/26/138 | 55.1% | 51.2%–58.8% | 2/4 |
| [memory-masked-vs-board](raw/swb-research-1209-183730/results/memory-masked-vs-board.json) | 156/0/68 | 69.6% | 65.2%–74.1% | 4/4 |
| [memory-masked-vs-face](raw/swb-research-1209-183730/results/memory-masked-vs-face.json) | 190/0/34 | 84.8% | 80.8%–88.4% | 4/4 |
| [memory-visible-vs-board](raw/swb-research-1209-183730/results/memory-visible-vs-board.json) | 141/2/81 | 63.4% | 59.1%–67.9% | 2/4 |
| [memory-visible-vs-face](raw/swb-research-1209-183730/results/memory-visible-vs-face.json) | 182/1/41 | 81.5% | 77.7%–85.3% | 2/4 |
| [memory-visible-vs-masked](raw/swb-research-1209-183730/results/memory-visible-vs-masked.json) | 205/12/231 | 47.1% | 43.9%–50.3% | 2/4 |
| [order-113-visible-vs-masked](raw/swb-research-1209-194509/results/order-113-visible-vs-masked.json) | 221/16/211 | 51.1% | 47.7%–54.5% | 4/4 |
| [order-229-visible-vs-masked](raw/swb-research-1209-194509/results/order-229-visible-vs-masked.json) | 215/18/215 | 50.0% | 46.8%–53.2% | 4/4 |
| [leader-visible-vs-masked](raw/swb-research-1209-210120/results/leader-visible-vs-masked.json) | 221/4/223 | 49.8% | 46.4%–53.5% | 2/4 |
| [belief-learned-vs-control](raw/swb-research-1209-224030/results/belief-learned-vs-control.json) | 225/17/206 | 52.1% | 48.9%–55.5% | 2/4 |
| [replica-647-vs-init](raw/swb-research-1209-232350/results/replica-647-vs-init.json) | 224/0/0 | 100.0% | 97.4%–100.0%（单侧） | 4/4 |
| [replica-983-vs-init](raw/swb-research-1209-232350/results/replica-983-vs-init.json) | 224/0/0 | 100.0% | 97.4%–100.0%（单侧） | 4/4 |
| [tactical-baseline-vs-board](raw/tactical-baseline-vs-board.json) | 344/10/94 | 77.9% | 74.9%–80.9% | 2/4 |
| [tactical-residual-vs-board](raw/tactical-residual-vs-board.json) | 345/10/93 | 78.1% | 74.9%–81.2% | 2/4 |
| [target-role-ppo-arena](raw/target-role-ppo-arena.json) | 7/0/49 | 12.5% | 未估计 | 2/4 |
| [tiny-128-vs-init](raw/tiny-128-vs-init.json) | 129/2/37 | 77.4% | 72.9%–82.4% | 4/4 |
| [tiny-1m-vs-board](raw/tiny-1m-vs-board.json) | 227/0/109 | 67.6% | 63.7%–71.7% | 4/4 |
| [tiny-1m-vs-face](raw/tiny-1m-vs-face.json) | 368/0/80 | 82.1% | 79.0%–85.3% | 4/4 |
| [tiny-1m-vs-init](raw/tiny-1m-vs-init.json) | 374/1/73 | 83.6% | 80.7%–86.4% | 4/4 |
| [tiny-1m-vs-random](raw/tiny-1m-vs-random.json) | 220/0/4 | 98.2% | 96.9%–99.6% | 4/4 |
| [tiny-256-vs-face](raw/tiny-256-vs-face.json) | 137/0/31 | 81.5% | 77.4%–85.7% | 4/4 |
| [tiny-2m-vs-board](raw/tiny-2m-vs-board.json) | 150/7/67 | 68.5% | 64.7%–72.3% | 4/4 |
| [tiny-2m-vs-frozen-1m](raw/tiny-2m-vs-frozen-1m.json) | 122/4/98 | 55.4% | 50.9%–59.8% | 4/4 |
| [tiny-4m-vs-board](raw/tiny-4m-vs-board.json) | 151/7/66 | 69.0% | 64.7%–73.2% | 4/4 |
| [tiny-4m-vs-frozen-1m](raw/tiny-4m-vs-frozen-1m.json) | 107/4/113 | 48.7% | 44.4%–53.1% | 4/4 |
| [tiny-512-vs-face](raw/tiny-512-vs-face.json) | 136/0/32 | 81.0% | 76.8%–85.1% | 4/4 |
| [tiny-6m-vs-board](raw/tiny-6m-vs-board.json) | 164/2/58 | 73.7% | 69.2%–78.1% | 4/4 |
| [tiny-6m-vs-frozen-1m](raw/tiny-6m-vs-frozen-1m.json) | 122/1/101 | 54.7% | 50.0%–59.4% | 4/4 |
| [tiny-768-vs-face](raw/tiny-768-vs-face.json) | 128/0/40 | 76.2% | 72.0%–80.4% | 4/4 |
| [tiny-8m-vs-board](raw/tiny-8m-vs-board.json) | 170/5/49 | 77.0% | 73.0%–80.8% | 4/4 |
| [tiny-8m-vs-frozen-1m](raw/tiny-8m-vs-frozen-1m.json) | 129/3/92 | 58.3% | 54.2%–62.5% | 4/4 |
| [tiny-extended-vs-1m](raw/tiny-extended-vs-1m.json) | 258/7/183 | 58.4% | 55.0%–61.5% | 4/4 |
| [tiny-extended-vs-face](raw/tiny-extended-vs-face.json) | 395/1/52 | 88.3% | 85.8%–90.5% | 4/4 |
| [tiny-h0-vs-face](raw/tiny-h0-vs-face.json) | 381/4/63 | 85.5% | 82.7%–88.2% | 4/4 |
| [tiny-h0-vs-h24](raw/tiny-h0-vs-h24.json) | 230/4/214 | 51.8% | 48.3%–55.1% | 4/4 |
| [tiny-init-vs-board](raw/tiny-init-vs-board.json) | 63/0/161 | 28.1% | 24.1%–32.1% | 1/4 |
| [tiny-initial-holdout-vs-face](raw/tiny-initial-holdout-vs-face.json) | 150/0/298 | 33.5% | 29.9%–36.8% | 1/4 |
| [tiny-initial-vs-face](raw/tiny-initial-vs-face.json) | 85/1/138 | 38.2% | 33.9%–42.4% | 1/4 |
| [tiny-parent-vs-board](raw/tiny-parent-vs-board.json) | 149/0/75 | 66.5% | 61.6%–71.4% | 4/4 |

![冻结残局完成率与 T4 的完整 PPO 吞吐](research-results.png)

### 有多个合法候选的学习方决策

每个环境行动都推进游戏。仅有一个合法动作时，掩码后的策略概率为 1，该步的策略梯度为零，仍可产生价值训练样本。下表只对新增计数器的运行给出精确分母。多个合法编号也可能通向等价结果。

| 运行 | 总决策 | 多候选 | 强制结束回合 | 强制其他动作 | 学习方多候选 | 学习方多候选/s |
|---|---:|---:|---:|---:|---:|---:|
| [amp-trainer-resume](raw/amp-trainer-resume/summary.json) | 80 | 73 | 5 | 2 | 73 | 2.6 |
| [amp-trainer-smoke](raw/amp-trainer-smoke/summary.json) | 48 | 38 | 10 | 0 | 38 | 2.3 |
| [belief-smoke-control](raw/belief-smoke-control/summary.json) | 64 | 37 | 27 | 0 | 37 | 3.1 |
| [belief-smoke-learned](raw/belief-smoke-learned/summary.json) | 64 | 37 | 27 | 0 | 37 | 3.3 |
| [belief-smoke-resume](raw/belief-smoke-resume/summary.json) | 32 | 24 | 8 | 0 | 24 | 4.0 |
| [board-clock-speed-1031-base](raw/board-clock-speed-1031-base/summary.json) | 3,072 | 2,577 | 439 | 56 | 2,577 | 99.2 |
| [board-clock-speed-1031-visible](raw/board-clock-speed-1031-visible/summary.json) | 3,072 | 2,577 | 440 | 55 | 2,577 | 113.7 |
| [board-clock-speed-1247-base](raw/board-clock-speed-1247-base/summary.json) | 3,072 | 2,547 | 481 | 44 | 2,547 | 150.7 |
| [board-clock-speed-1247-visible](raw/board-clock-speed-1247-visible/summary.json) | 3,072 | 2,548 | 481 | 43 | 2,548 | 118.9 |
| [board-clock-speed-841-base](raw/board-clock-speed-841-base/summary.json) | 3,072 | 2,560 | 465 | 47 | 2,560 | 137.9 |
| [board-clock-speed-841-visible](raw/board-clock-speed-841-visible/summary.json) | 3,072 | 2,564 | 464 | 44 | 2,564 | 124.5 |
| [board-clock-speed-947-base](raw/board-clock-speed-947-base/summary.json) | 3,072 | 2,591 | 434 | 47 | 2,591 | 133.7 |
| [board-clock-speed-947-visible](raw/board-clock-speed-947-visible/summary.json) | 3,072 | 2,587 | 438 | 47 | 2,587 | 118.1 |
| [choice-opportunity-fp32-cpu](raw/choice-opportunity-fp32-cpu/summary.json) | 5,120 | 4,610 | 438 | 72 | 4,610 | 39.8 |
| [choice-opportunity-tiny](raw/choice-opportunity-tiny/summary.json) | 2,048 | 1,638 | 375 | 35 | 1,493 | 1.6 |
| [clock-ppo-command](raw/clock-ppo-command/summary.json) | 393,216 | 329,895 | 58,033 | 5,288 | 303,877 | 97.4 |
| [clock-ppo-turn](raw/clock-ppo-turn/summary.json) | 393,216 | 320,123 | 67,147 | 5,946 | 293,183 | 94.5 |
| [current-batch-1531-none](raw/current-batch-1531-none/summary.json) | 16,384 | 13,547 | 2,613 | 224 | 13,547 | 356.7 |
| [current-batch-1531-visible](raw/current-batch-1531-visible/summary.json) | 16,384 | 13,542 | 2,616 | 226 | 13,542 | 345.7 |
| [current-batch-2203-none](raw/current-batch-2203-none/summary.json) | 16,384 | 13,628 | 2,542 | 214 | 13,628 | 359.7 |
| [current-batch-2203-visible](raw/current-batch-2203-visible/summary.json) | 16,384 | 13,613 | 2,551 | 220 | 13,613 | 351.7 |
| [fusion-ppo-191-control](raw/fusion-ppo-191-control/summary.json) | 262,144 | 211,893 | 46,296 | 3,955 | 195,745 | 99.8 |
| [fusion-ppo-191-guarded](raw/fusion-ppo-191-guarded/summary.json) | 262,144 | 210,223 | 47,952 | 3,969 | 194,312 | 96.9 |
| [fusion-ppo-307-control](raw/fusion-ppo-307-control/summary.json) | 262,144 | 212,328 | 45,819 | 3,997 | 196,795 | 100.4 |
| [fusion-ppo-307-guarded](raw/fusion-ppo-307-guarded/summary.json) | 262,144 | 211,640 | 46,523 | 3,981 | 195,088 | 93.6 |
| [fusion-ppo-preflight](raw/fusion-ppo-preflight/summary.json) | 2,048 | 1,678 | 343 | 27 | 1,678 | 142.8 |
| [leader-integrated-resume](raw/leader-integrated-resume/summary.json) | 128 | 111 | 15 | 2 | 111 | 28.9 |
| [leader-integrated-smoke](raw/leader-integrated-smoke/summary.json) | 64 | 50 | 13 | 1 | 50 | 25.1 |
| [migration-10m-v9-fresh](raw/migration-10m-v9-fresh/summary.json) | 256 | 186 | 67 | 3 | 186 | 3.0 |
| [migration-10m-v9-resumed](raw/migration-10m-v9-resumed/summary.json) | 128 | 100 | 25 | 3 | 100 | 3.0 |
| [migration-10m-v91-fresh](raw/migration-10m-v91-fresh/summary.json) | 256 | 186 | 67 | 3 | 186 | 2.4 |
| [migration-10m-v91-resumed](raw/migration-10m-v91-resumed/summary.json) | 128 | 100 | 25 | 3 | 100 | 3.0 |
| [small-t4-to-3050](raw/small-t4-to-3050/summary.json) | 8,192 | 6,977 | 1,088 | 127 | 6,236 | 166.2 |
| [memory-profile-masked](raw/swb-research-1209-163811/results/memory-profile-masked/summary.json) | 8,192 | 7,142 | 929 | 121 | 7,142 | 587.0 |
| [memory-profile-visible](raw/swb-research-1209-163811/results/memory-profile-visible/summary.json) | 8,192 | 7,142 | 923 | 127 | 7,142 | 589.1 |
| [scale-learn](raw/swb-research-1209-170728/results/scale-learn/summary.json) | 4,481,024 | 3,782,406 | 639,042 | 59,576 | 3,400,382 | 747.9 |
| [memory-masked](raw/swb-research-1209-183730/results/memory-masked/summary.json) | 1,044,480 | 832,944 | 195,678 | 15,858 | 791,340 | 478.7 |
| [memory-profile-masked](raw/swb-research-1209-183730/results/memory-profile-masked/summary.json) | 8,192 | 7,117 | 961 | 114 | 7,117 | 579.6 |
| [memory-profile-visible](raw/swb-research-1209-183730/results/memory-profile-visible/summary.json) | 8,192 | 7,163 | 913 | 116 | 7,163 | 590.5 |
| [memory-visible](raw/swb-research-1209-183730/results/memory-visible/summary.json) | 1,044,480 | 831,054 | 196,066 | 17,360 | 789,716 | 476.8 |
| [order-113-masked](raw/swb-research-1209-194509/results/order-113-masked/summary.json) | 1,032,192 | 822,607 | 194,159 | 15,426 | 782,029 | 830.1 |
| [order-113-visible](raw/swb-research-1209-194509/results/order-113-visible/summary.json) | 1,032,192 | 829,618 | 187,011 | 15,563 | 789,667 | 835.8 |
| [order-229-masked](raw/swb-research-1209-194509/results/order-229-masked/summary.json) | 1,032,192 | 828,557 | 188,589 | 15,046 | 789,143 | 835.4 |
| [order-229-visible](raw/swb-research-1209-194509/results/order-229-visible/summary.json) | 1,032,192 | 824,290 | 191,403 | 16,499 | 784,966 | 830.9 |
| [leader-masked](raw/swb-research-1209-210120/results/leader-masked/summary.json) | 2,080,768 | 1,673,800 | 374,210 | 32,758 | 1,591,291 | 591.6 |
| [leader-profile-masked](raw/swb-research-1209-210120/results/leader-profile-masked/summary.json) | 32,768 | 29,190 | 3,159 | 419 | 29,190 | 721.3 |
| [leader-profile-visible](raw/swb-research-1209-210120/results/leader-profile-visible/summary.json) | 32,768 | 29,353 | 2,965 | 450 | 29,353 | 751.8 |
| [leader-visible](raw/swb-research-1209-210120/results/leader-visible/summary.json) | 2,080,768 | 1,658,186 | 390,018 | 32,564 | 1,573,855 | 584.3 |
| [belief-control](raw/swb-research-1209-224030/results/belief-control/summary.json) | 1,032,192 | 867,805 | 149,229 | 15,158 | 834,143 | 872.7 |
| [belief-learned](raw/swb-research-1209-224030/results/belief-learned/summary.json) | 1,032,192 | 860,321 | 156,912 | 14,959 | 819,414 | 860.1 |
| [belief-profile-control](raw/swb-research-1209-224030/results/belief-profile-control/summary.json) | 32,768 | 27,053 | 5,208 | 507 | 27,053 | 985.8 |
| [belief-profile-learned](raw/swb-research-1209-224030/results/belief-profile-learned/summary.json) | 32,768 | 27,169 | 5,090 | 509 | 27,169 | 941.5 |
| [replica-647](raw/swb-research-1209-232350/results/replica-647/summary.json) | 1,032,192 | 823,595 | 192,422 | 16,175 | 784,632 | 816.8 |
| [replica-983](raw/swb-research-1209-232350/results/replica-983/summary.json) | 1,032,192 | 822,105 | 193,747 | 16,340 | 784,461 | 813.8 |
| [target-role-ppo](raw/target-role-ppo/summary.json) | 64 | 50 | 13 | 1 | 50 | 26.4 |
| [target-role-ppo-resume](raw/target-role-ppo-resume/summary.json) | 128 | 112 | 13 | 3 | 112 | 30.7 |

![相同保留机会上的扩展训练学习曲线](learning-curves.png)

### 学习轨迹

每局双方行动与额外选择均计入决策，历史对手的行动从 policy loss 中排除。下表的累计经验按模型最后一次更新编号计算，中断前后重复走过的更新不会叠加进模型经验。实际付费仍包含重算。

| 运行 | 训练种子 | 日志段总决策 | 本段策略样本 | 最后可恢复累计决策 |
|---|---:|---:|---:|---:|
| [tiny-1m-local](raw/tiny-1m-local/updates.jsonl) | 41 | 1,048,576 | 955,369 | 1,048,576 |
| [tiny-extended](raw/tiny-extended/updates.jsonl) | 41 | 7,178,240 | 6,464,970 | 8,226,816 |
| [tiny-h0-1m](raw/tiny-h0-1m/updates.jsonl) | 41 | 1,048,576 | 955,198 | 1,048,576 |
| [swb-research-1209-124559 / learn](raw/swb-research-1209-124559/results/learn/updates.jsonl) | 41 | 219,136 | 219,136 | 131,072 |
| [swb-research-1209-131759 / learn](raw/swb-research-1209-131759/results/learn/updates.jsonl) | 41 | 917,504 | 838,264 | 1,048,576 |
| [swb-research-1209-143502 / study-initial](raw/swb-research-1209-143502/results/study-initial/updates.jsonl) | 41 | 1,048,576 | 998,471 | 1,048,576 |
| [swb-research-1209-143502 / study-remaining](raw/swb-research-1209-143502/results/study-remaining/updates.jsonl) | 41 | 1,048,576 | 999,381 | 1,048,576 |
| [swb-research-1209-151913 / scale-learn](raw/swb-research-1209-151913/results/scale-learn/updates.jsonl) | 41 | 4,653,056 | 4,197,494 | 5,505,024 |
| [swb-research-1209-163811 / memory-masked](raw/swb-research-1209-163811/results/memory-masked/updates.jsonl) | 73 | 940,032 | 899,304 | 524,288 |
| [swb-research-1209-170728 / scale-learn](raw/swb-research-1209-170728/results/scale-learn/updates.jsonl) | 41 | 4,497,408 | 4,043,156 | 10,002,432 |
| [swb-research-1209-183730 / memory-masked](raw/swb-research-1209-183730/results/memory-masked/updates.jsonl) | 73 | 1,048,576 | 996,093 | 1,048,576 |
| [swb-research-1209-183730 / memory-visible](raw/swb-research-1209-183730/results/memory-visible/updates.jsonl) | 73 | 1,048,576 | 996,115 | 1,048,576 |
| [swb-research-1209-194509 / order-113-masked](raw/swb-research-1209-194509/results/order-113-masked/updates.jsonl) | 113 | 1,048,576 | 997,074 | 1,048,576 |
| [swb-research-1209-194509 / order-113-visible](raw/swb-research-1209-194509/results/order-113-visible/updates.jsonl) | 113 | 1,048,576 | 998,456 | 1,048,576 |
| [swb-research-1209-194509 / order-229-masked](raw/swb-research-1209-194509/results/order-229-masked/updates.jsonl) | 229 | 1,048,576 | 999,288 | 1,048,576 |
| [swb-research-1209-194509 / order-229-visible](raw/swb-research-1209-194509/results/order-229-visible/updates.jsonl) | 229 | 1,048,576 | 998,887 | 1,048,576 |
| [swb-research-1209-210120 / leader-masked](raw/swb-research-1209-210120/results/leader-masked/updates.jsonl) | 137 | 2,097,152 | 1,994,860 | 2,097,152 |
| [swb-research-1209-210120 / leader-visible](raw/swb-research-1209-210120/results/leader-visible/updates.jsonl) | 137 | 2,097,152 | 1,991,005 | 2,097,152 |
| [swb-research-1209-224030 / belief-control](raw/swb-research-1209-224030/results/belief-control/updates.jsonl) | 271 | 1,048,576 | 1,008,025 | 1,048,576 |
| [swb-research-1209-224030 / belief-learned](raw/swb-research-1209-224030/results/belief-learned/updates.jsonl) | 271 | 1,048,576 | 999,200 | 1,048,576 |

同为 1M 的 Tiny，H0 对 H24，448 局换边得分 51.79%，95% 区间 48.33%–55.14%。[原始评估](raw/tiny-h0-vs-h24.json)

当前可知牌堆对起始牌表，224 局换边得分 51.34%，95% 区间 46.65%–56.03%。[原始评估](raw/swb-research-1209-143502/results/remaining-vs-initial-deck.json)

读取公开死亡统计对同参数屏蔽组，448 局换边得分 47.10%，95% 区间 43.86%–50.33%。[原始评估](raw/swb-research-1209-183730/results/memory-visible-vs-masked.json)

扩展 Tiny 对冻结的 1M Tiny，448 局换边得分 58.37%，95% 区间 55.02%–61.50%。[原始评估](raw/tiny-extended-vs-1m.json)

v6 主战者修正可见对同参数屏蔽组，448 局换边得分 49.78%，95% 区间 46.43%–53.46%。[原始评估](raw/swb-research-1209-210120/results/leader-visible-vs-masked.json)

场上位置可见对屏蔽组，训练种子 113，448 局换边得分 51.12%，95% 区间 47.66%–54.46%。[原始评估](raw/swb-research-1209-194509/results/order-113-visible-vs-masked.json)

场上位置可见对屏蔽组，训练种子 229，448 局换边得分 50.00%，95% 区间 46.76%–53.24%。[原始评估](raw/swb-research-1209-194509/results/order-229-visible-vs-masked.json)

Small 对自身冻结初始化取得 336/336 胜。所有 168 对的结果相同，普通重抽样会退化为零宽区间。在各机会种子独立、牌组等权的假设下，全部换边对均满分的概率不超过总体平均对局得分的 168 次方；据此得到单侧 95% 下界 98.23%。该界针对这组对手和七副牌。

在另一组固定 face 对战中统计贪心策略的实际选择。模型的初始化方式可以让某些动作几乎从不被选择，因此与初始策略对战的得分需要结合这些分母理解。

| 被测策略 | 对 face 得分 | 普通出牌次数 | 有可出牌时结束回合 | 可攻击领袖时实际攻击 |
|---|---:|---:|---:|---:|
| [small-1m](raw/behavior-small-1m.json) | 82.6% | 1,099 | 0/1,649 | 625/1,608 |
| [small-initial](raw/behavior-small-initial.json) | 0.0% | 0 | 603/971 | 0/110 |
| [tiny-1m](raw/behavior-tiny-1m.json) | 77.7% | 948 | 50/1,718 | 666/1,241 |
| [tiny-initial](raw/behavior-tiny-initial.json) | 40.2% | 1,762 | 31/2,694 | 260/1,769 |
| [board-clock-arena-masked](raw/board-clock-arena-masked.json) | 28.3% | 2,562 | 1,684/6,445 | 1,137/2,251 |
| [board-clock-arena-parent](raw/board-clock-arena-parent.json) | 79.9% | 5,174 | 472/9,724 | 2,177/7,304 |
| [board-clock-arena-visible-gated](raw/board-clock-arena-visible-gated.json) | 79.2% | 5,166 | 475/9,710 | 2,173/7,305 |
| [board-clock-arena-visible](raw/board-clock-arena-visible.json) | 32.6% | 4,399 | 1,996/9,777 | 934/3,118 |
| [tactical-baseline-vs-board](raw/tactical-baseline-vs-board.json) | 77.9% | 4,887 | 449/8,294 | 2,257/5,481 |
| [tactical-residual-vs-board](raw/tactical-residual-vs-board.json) | 78.1% | 4,864 | 448/8,259 | 2,250/5,457 |

相同保留种子下的冻结策略对局，单元格为行策略的得分。每条已测边使用 224 局，反向格由换边对照取补数。对角格按对称性填 50%。[原始矩阵与区间](raw/checkpoint-tournament.json)

| 行策略 | tiny-init | tiny-h24-1m | tiny-h0-1m | small-h24-1m | tiny-h24-4m |
|---|---:|---:|---:|---:|---:|
| tiny-init | 50.0% | 12.5% | 12.1% | 12.9% | 11.8% |
| tiny-h24-1m | 87.5% | 50.0% | 46.4% | 52.9% | 43.5% |
| tiny-h0-1m | 87.9% | 53.6% | 50.0% | 56.7% | 45.1% |
| small-h24-1m | 87.1% | 47.1% | 43.3% | 50.0% | 42.6% |
| tiny-h24-4m | 88.2% | 56.5% | 54.9% | 57.4% | 50.0% |

### 同一批机会上的能力变化

每行把当前检查点与其自己的 1M 父检查点比较。控场得分差按同一开局和双方座位配对，在牌组内重抽机会种子。残局给出 240 个固定题中从失败转为成功、从成功转为失败的题数。模板之间的差异可在原始归档查看。

| 策略与里程碑 | 对固定控场的得分差（百分点） | 95% 配对区间 | 新解 / 退步题数 | 完整斩杀率 |
|---|---:|---:|---:|---:|
| small 2M | [+1.1](raw/scale-2m-vs-board.json) | -3.3 至 +5.8 | [0 / 18](raw/stress-scale-2m.json) | 50.8% |
| small 4M | [+2.2](raw/scale-4m-vs-board.json) | -3.1 至 +7.6 | [10 / 26](raw/stress-scale-4m.json) | 51.7% |
| small 6M | [+1.3](raw/scale-6m-vs-board.json) | -3.1 至 +5.8 | [10 / 0](raw/stress-scale-6m.json) | 62.5% |
| small 8M | [+6.7](raw/scale-8m-vs-board.json) | +2.0 至 +11.6 | [50 / 30](raw/stress-scale-8m.json) | 66.7% |
| small 10M | [+7.6](raw/scale-10m-vs-board.json) | +3.3 至 +12.1 | [28 / 4](raw/stress-scale-10m.json) | 68.3% |
| tiny 2M | [+2.0](raw/tiny-2m-vs-board.json) | -2.7 至 +6.9 | [48 / 0](raw/stress-tiny-extended-2m.json) | 62.9% |
| tiny 4M | [+2.5](raw/tiny-4m-vs-board.json) | -3.1 至 +8.3 | [12 / 40](raw/stress-tiny-extended-4m.json) | 31.2% |
| tiny 6M | [+7.1](raw/tiny-6m-vs-board.json) | +1.3 至 +12.9 | [21 / 20](raw/stress-tiny-extended-6m.json) | 43.3% |
| tiny 8M | [+10.5](raw/tiny-8m-vs-board.json) | +5.1 至 +16.3 | [65 / 6](raw/stress-tiny-extended-8m.json) | 67.5% |

### 从未用于本次训练的主教牌组

从三份历史存档取出相同的 40 张牌。本次自博弈的七副牌中没有主教，主教的 16 种牌有 13 种未出现在训练初始牌表。先通过两个引擎入口的 60 局、5,666 次决策对照，再用冻结的控场脚本测试。每列有 84 局，覆盖七种熟悉对局、六个机会种子和两种牌组先后手。区间按熟悉职业对局分层、同种子换边成对重抽样。这里只留出了一副牌，对未知单卡效果的官方一致性仍需单验。[牌表与入口核查](raw/heldout-haven-qualified.json)

| 冻结模型 | 自己使用主教（95% 区间） | 对手使用主教（95% 区间） |
|---|---:|---:|
| [scale-10m](raw/heldout-haven-scale-10m.json) | 61.9%（54.8%–67.9%） | 73.8%（66.1%–81.5%） |
| [scale-4m](raw/heldout-haven-scale-4m.json) | 67.9%（60.7%–75.0%） | 60.7%（53.6%–67.9%） |
| [scale-parent](raw/heldout-haven-scale-parent.json) | 48.8%（40.5%–56.0%） | 64.3%（56.0%–72.6%） |
| [small-1m](raw/heldout-haven-small-1m.json) | 70.2%（61.9%–78.6%） | 57.1%（50.0%–64.3%） |
| [small-initial](raw/heldout-haven-small-initial.json) | 0.0%（单侧 0.0%–6.9%） | 0.0%（单侧 0.0%–6.9%） |
| [tiny-1m](raw/heldout-haven-tiny-1m.json) | 57.1%（46.4%–67.9%） | 56.0%（45.2%–65.5%） |
| [tiny-4m](raw/heldout-haven-tiny-4m.json) | 65.5%（57.1%–73.8%） | 58.9%（48.8%–68.5%） |
| [tiny-h0-1m](raw/heldout-haven-tiny-h0-1m.json) | 72.6%（64.3%–81.0%） | 57.1%（48.8%–65.5%） |
| [tiny-initial](raw/heldout-haven-tiny-initial.json) | 39.3%（31.0%–48.8%） | 17.9%（11.9%–25.0%） |

在相同牌组、种子、先后手及模型持有职业上逐局相减。以下是得分变化与 95% 配对区间，单位为百分点。

| 模型比较 | 自己使用主教 | 对手使用主教 |
|---|---:|---:|
| tiny-1m 对 tiny-initial | +17.9（+4.8 至 +31.0） | +38.1（+27.4 至 +48.8） |
| small-1m 对 small-initial | +70.2（+61.9 至 +78.6） | +57.1（+50.0 至 +64.3） |
| small-1m 对 tiny-1m | +13.1（+1.2 至 +25.0） | +1.2（-9.5 至 +11.9） |
| tiny-h0-1m 对 tiny-1m | +15.5（+3.6 至 +27.4） | +1.2（-7.1 至 +9.5） |
| tiny-4m 对 tiny-1m | +8.3（-4.8 至 +20.2） | +3.0（-9.5 至 +15.5） |
| scale-4m 对 scale-parent | +19.0（+9.5 至 +29.8） | -3.6（-13.1 至 +6.0） |
| scale-10m 对 scale-parent | +13.1（+4.8 至 +21.4） | +9.5（+0.6 至 +19.0） |

### 价值头在真实自博弈中的预测误差

对每个检查点另跑 196 局，覆盖七副牌全部 49 种有序配对，各四个新种子。两边从同一冻结策略按概率采样。标签是当前行动者最终所得的 ±1 或 0，按剩余决策折扣 γ=0.99。先在每局内求均方误差，再对每局等权平均。不同模型会采到不同状态，因此各自与同轨迹恒预测 0 比较。末局距离只用于事后分组。区间按有序牌组分层、整局重抽样。

| 模型 | 实测决策 | MSE | 零预测 MSE | MSE 差（95% 区间） | 距终局 1–8 步的差 | 距终局 33+ 步的差 |
|---|---:|---:|---:|---:|---:|---:|
| [scale-10m](raw/critic-scale-10m.json) | 33,219 | 0.227 | 0.486 | -0.259（-0.291 至 -0.225） | -0.710 | -0.114 |
| [scale-4m](raw/critic-scale-4m.json) | 18,217 | 0.246 | 0.508 | -0.262（-0.290 至 -0.232） | -0.776 | -0.102 |
| [small-1m](raw/critic-small-1m.json) | 14,955 | 0.273 | 0.527 | -0.254（-0.288 至 -0.218） | -0.777 | -0.090 |
| [tiny-1m](raw/critic-tiny-1m.json) | 14,603 | 0.296 | 0.531 | -0.235（-0.270 至 -0.198） | -0.707 | -0.091 |
| [tiny-4m](raw/critic-tiny-4m.json) | 18,291 | 0.281 | 0.530 | -0.249（-0.275 至 -0.221） | -0.700 | -0.108 |
| [tiny-h0-1m](raw/critic-tiny-h0-1m.json) | 17,757 | 0.250 | 0.522 | -0.272（-0.302 至 -0.237） | -0.778 | -0.100 |
| [tiny-initial](raw/critic-tiny-initial.json) | 18,090 | 0.672 | 0.480 | +0.192（+0.182 至 +0.202） | +0.353 | +0.151 |

### 一步计数如何受到融合菜单的影响

Small 10M 对固定控场的 224 局最高分策略有 4 局达到 2,000 次命令上限。逐步重放全部相符。模型交替选择打开融合和取消融合，每局 1,899–1,951 次重访相同的完整玩家输入、合法掩码和行动方。两步后双方实际游戏区域与机会随机数亦相同，内部请求序号等记账仍会推进。[逐局复现](raw/menu-cycles.json)

| 392 局每行为 | 至少一次严格重复的局数 | 两步重复占全部命令（95% 区间） | 各局先取占比再平均 | 游戏截断 |
|---|---:|---:|---:|---:|
| [均匀](raw/fusion-cycle-exposure-uniform.json) | 0 | 0.0% [0.0%, 0.0%] | 0.00% | 0 |
| [Small 4M 按训练策略采样](raw/fusion-cycle-exposure-small4m.json) | 3 | 13.2% [0.0%, 23.6%] | 0.71% | 2 |
分母会改变结论。少数很长的对局占据大量 PPO 样本。整局重采样区间对每种牌组配对分层，只覆盖本批机会的统计波动。
在已经进入稳定循环的四个局面，设打开该融合的概率为 p、取消概率为 q，独立采样时连续 k 次回到原局面的概率为 (pq)ᵏ。Small 10M 温度 1 下，直到选择其他动作之前的平均循环次数在四局中从 42.0 到 23890830.6 不等；从取样点一直重复到步数上限的条件概率从 0.0% 到 100.0%。这是给定局面的策略概率。每种权重及局面另有 64 次真实引擎采样核对。[条件概率与原生采样](raw/fusion-cycle-law.json)
原 224 个开局的 224 对平行比赛中，只有玩家刚打开并取消同一融合、且完整输入和掩码逐字节回到原样时，才在策略内改选其他合法动作。4 局触发，截断从 4 到 1，累计决策从 26,852 到 21,406；最终得分差 +0.2 个百分点，95% 区间 [-0.4, +0.9]。[成对实战](raw/fusion-cycle-replication.json)
修正规则后的独立开局的 448 对平行比赛中，只有玩家刚打开并取消同一融合、且完整输入和掩码逐字节回到原样时，才在策略内改选其他合法动作。13 局触发，截断从 13 到 1，累计决策从 62,444 到 41,028；最终得分差 +1.1 个百分点，95% 区间 [+0.4, +1.8]。[成对实战](raw/fusion-cycle-heldout.json)

### 创造物从投入材料到本回合取胜

七套牌的均匀合法策略、固定场面策略与冻结 Small 4M 各完成 392 局，共 1,176 局、112,941 个命令。每种策略都抽到并实际打出全部 98 个初始身份。34 个静态列出的额外身份中合计见到 33 个，唯一缺项为卓越创造物 Ω。接触一张牌只能定位测试缺口，单次打出无法验证其所有效果。[逐牌、逐策略接触记录](raw/card-contact-census.json)

顺着 Ω 的缺项回查融合链，12 条定向路径中有 5 条在旧版结算错误。投入未来或过往核心的 1 费材料被再次计入下一形态的费用。攻击创造物变成 α 后，旧材料还会代替 β 或 γ。融合材料账本现保留完整来源，判断配方时从上次变身后的第一份材料开始。[卡面配方](https://game8.jp/shadowverse-beyond/698843) · [旧版实测](raw/artifact-stages-before.json) · [修复后 12 条路径](raw/rules65-stages.json)

原始米乌与龙族牌表、相同种子和命令，在 6 个合作构造的正常开局里，投入 γ、从未投入 β 的 α 原先全部变成 Ω，修后全部保留 α。Game 和 BatchEnv 在每一步给出相同视角、遮罩、行动方和奖励。回归含 66 个 Rust 测试、56 个原生 Python 测试、156 张卡／270 场景／732 次执行、1,176 对隐信息干预和 1,001 局双入口回放。[原牌表与全部命令](raw/artifact-constructed-before.json) · [修复后逐局结果](raw/rules65-unchanged-decks.json) · [验收清单](raw/rules65-validation.json)

正对照只把米乌牌表的一张愚劣的兵器换成第三张艾萨克，保留合法的 40 张构筑。用三张攻击创造物分别制造 α、β、γ，再让 α 同时融合 β、γ，在 6 个正常起手中全部得到 Ω。此处用牌和对手均为定向策略，无法据此估计天梯发生率。[合法起手至 Ω 的双入口轨迹](raw/rules65-three-isaac.json)

给两张同名 α 各投入 β 和 γ，交换对应关系后，经过 40 次共同菜单操作和两个回合，双方手牌布局、112 项遮罩和原 2,988 字节完全相同。给其中一张再投入一张 β，若此前吃过 γ，就能当回合打出 Ω 并疾驰斩杀 10 血对手。若此前吃过 β，则仍为 α。等概率两种世界，在这两个约定方案中，旧输入的最高得分为 50%，记得对应关系可达 100%。这是对固定战术的上界，未求解整局纳什策略。[四条真实续着与胜负](raw/pov7-memory.json)

v7 增加 72 字节。9 个己方手牌槽分别编码当前形态亲自投入的张数、印刷总费、不同身份数和规则命名材料位图。反例仅在偏移 [2994, 3002] 出现差异，v6 前缀仍逐字节相同。复制敌方手牌不会透露对方原来投入的私密材料。v7 已通过 60 个原生 Python 测试、1,176 对隐藏世界及 1,001 局双入口对照。[v7 验收](raw/pov7-validation.json)

冻结 10M Small，只训练同样大小的 693 参数候选读出。用 192 对战术训练后，独立 256 对中可见组 512/512，屏蔽组 256/512。每个世界都执行两条真实后续命令直到斩杀或交回合。验证集合改变手牌顺序、保留材料身份、填充牌、对手血量及经过的历史长度。[冻结模型与验证数据摘要](raw/recipe-readout.json)

上述融合身份记忆在现有策略分布中罕见。目前对 1,568 局、190,702 个决策逐一检查，行动者持有已经投入当前形态材料的 α 共 0 个决策；定向战术收益和整局训练价值应分别衡量。[逐策略出现率](raw/recipe-observability.json)

将历史 Small 4M 的 392 局逐局重新切分，在相同命令前缀上对比 r64 与 r65，编码、合法性、融合结果或终局出现差异的有 0 局。遇到历史命令失效就在该局停下，下局重新从种子开始。均匀策略的 1,001 局验收轨迹在修复前后的完整输入及动作哈希一致。[逐版本摘要](raw/artifact-trace-shift.json)

### 巴别隆城的下次回合结束能力

这张护符按自身在场时已经发动的次数改变结算。依次为随机敌方随从受 2 点伤害、己方主战者回复 2、敌方主战者受 2 并破坏护符。通过策动弃牌可延长倒数。两张同名护符先后入场，分别延长较早或较晚的一张，再让另一张自然消失。较早的存活时，在下个回合结束可斩杀 2 血对手；较晚的存活时只会回复。原 v7 对手的整份历史已相同，行动者的 3,060 字节和 112 项遮罩在 40 次相同菜单操作后也完全一致。[官方卡面](https://shadowverse-wb.com/en/deck/cardslist/card/?card_id=10703210) · [原版两条轨迹](raw/babelon-memory.json)
v8 对两方的各五个场位增加公开形态入场时间和可从公开时钟确定的有限监听次数，并记录最近事件当时能够公开确定的来源位置。每个输入 3,172 字节，前 3,060 字节保留 v7 语义。跳进中盘时未亲历的入场无法计时，保留未知。两条轨迹在行动者输入仅有两个字节不同。原梦魇训练牌表只带一张城；把其中一张 10351110 换为第二张城后，12 个合法正常开局全部复现下一次结束回合敌方 20→18 或仍为 20，两条轨迹的对手 v7 在其中 12 个开局相同。逐步核对了 Game 与 BatchEnv。独立 v8 通过 66 个 Rust、63 个 Python、原 156 卡／270 场景／732 次执行、1,176 对隐信息干预及 1,001 局双入口。[逐步双入口](raw/pov8-babelon-constructed.json) · [新视角反例](raw/pov8-babelon.json) · [验收](raw/pov8-validation.json)

从原始牌表正常开局，统计每种行为至少遇到过一次该阶段的局数。一次出现在右列，表示有城已触发两次且其拥有者选择结束回合。

| 原七套牌中的行为 | 完整游戏 | 牌组一方带城 | 在行动者场上见过第三段待发 | 在该阶段选择结束回合 |
|---|---:|---:|---:|---:|
| uniform | 392 | 104 | 2 | 2 |
| board | 392 | 104 | 0 | 0 |
| small4m | 392 | 104 | 2 | 2 |
| small10m | 392 | 104 | 2 | 2 |
游戏内可能有其他效果先结算。这里计数机会，未估算这一字段带来的胜率增益。[逐局出现率](raw/babelon-observability.json)

### 一条斩杀线能覆盖多少隐藏世界

从七副合法构筑中找到的四步斩杀均先在发现它的原种子上验证。随后只交换洗牌前同一合法牌表的两张不同牌，沿相同种子和实际命令从头重放。保留行动者每个边界完整披露逐字节相同、轮到自己时合法掩码相同的实例。私密诊断保证对手手牌多重集或按固定结束回合探测到的未来己方抽牌实际变化。每个根最多保留三种不同结果。仲裁者使用私有标签验证干预；模型从未收到这些标签。

| 原行为、改变项 | 原根局面 | 找到非平凡替代的根 | 替代世界 | 原定行动序列取胜 | 有失效替代的根 |
|---|---:|---:|---:|---:|---:|
| [board-opp_hand](raw/hidden-lethals-board-opp_hand.json) | 105 | 88 | 257 | 257 | 0 |
| [board-own_draw](raw/hidden-lethals-board-own_draw.json) | 105 | 91 | 264 | 257 | 3 |
| [uniform-opp_hand](raw/hidden-lethals-uniform-opp_hand.json) | 141 | 139 | 411 | 411 | 0 |
| [uniform-own_draw](raw/hidden-lethals-uniform-own_draw.json) | 141 | 112 | 308 | 305 | 1 |
这组替代世界是按不同隐藏结果选出的见证，比例不能直接解释为对局中的胜率或后验概率。

在原行动序列失效的正常开局，进一步求解有限信息博弈。玩家采取同一动作直到自己实际看到的后续披露不同，随后可以分支调整。每种未来抽牌保留一个能从开局达到的代表世界；权重取自身精确余牌中该身份的张数。这定义了一个有限先验，其他未枚举的牌序及真实对手策略不在此求解范围内。每个分支穷举四条非结束回合命令以内的合法行动。下表列出获胜权重。

| 原局种子 | 代表的余牌张数／全部 | 照原斩杀顺序 | 当时信息下最优 | 预先看穿各世界的上界 |
|---:|---:|---:|---:|---:|
| 14411329 | 18／18 | 2 | 2 | 2 |
| 14434152 | 15／15 | 1 | 2 | 2 |
| 14456208 | 16／17 | 1 | 1 | 1 |
| 14445567 | 21／21 | 1 | 1 | 1 |
其中一个米乌对龙族的局面，106 条既有命令、107 个信息边界全同。原路线中途抽到斯卡雷特可以斩杀；换一个可达牌序后，相同动作会摸到欧丝等其他牌。18 张余牌只有两张斯卡雷特。在每个身份一条代表续序的模型里，基于玩家真实信息的四步最佳胜率为 2/18。把这一根局面简单记作「必杀题」会高估可实现的能力。[每个信息集和动作的精确值](raw/topdeck-information-game.json) · [逐动作和卡面身份](raw/hidden-lethal-examples.json)

### 特权评估标签的抽牌方向

在 147 个普通开局，分别用两席视角预报双方三张自然抽牌，并用之后实际发生的抽牌事件核对。旧特权缓冲区从牌堆前端读，规则实际从尾端抽，1,764 个身份只有 72 个碰巧相符。单独修订后 1,764/1,764 全部匹配，短牌堆补零也通过。今晚 PPO 的行动和价值均只使用本方可见张量，特权缓冲区用于原生 ABI 的工作空间。修订前后 1,001 局的行动和整个 v8 输入哈希一致。[旧预报](raw/oracle-forecast-before.json) · [实际抽牌核对](raw/oracle81-draw-order.json) · [独立回归](raw/oracle81-validation.json)

### 场上历史提取的时间成本

本机四个原生工作线程、196 个环境与 128 步，12 个配对区块把三种执行顺序完整轮换两遍。v7 原生步骤为 45,200 决策/秒，v8 编码 3,172 字节为 44,214。新旧步骤耗时的区块中位比为 1.015，区间 0.966–1.093。每区块两种代码的全部 v7 前缀、动作、掩码和终局均相同。测试时有并行本地训练，数字只覆盖原生 step 和输出缓冲区写入；实际 PPO 速度采用前述独立训练记录。[逐区块计时和哈希](raw/pov8-native-throughput.json)

对保留的 1,240 个隐藏世界做了额外独立核查。双方适配器逐步执行至根，同时对行动者核对 103,771 个边界和 50,887 条自己实际选择过的完整命令描述。[逐行为和干预类核查](raw/hidden-lethals-qualification.json)

### 单独更换尚未发生的随机结算

离线克隆保留双方手牌、完整牌序、所有公开与私人历史，仅换掉尚未执行的效果随机流。正对照中巴别隆城第一段随机伤害在 256 个新种子下分别命中两个槽位 124、132 次；同一新种子逐次重放得到相同内部状态。对 246 个普通构筑的混合斩杀根，如果一条路径完全没有消耗引擎随机数，保留原结果；其余根各取 128 条未来随机流。固定见证照原命令，模型每一步重新读取当时可见的信息。[克隆隔离与重复性](raw/chance8-contract.json)

| 行动者 | 原种子成功 | 经过效果 RNG 的根 | 新随机流下成败均出现的根 | 平均成功率 |
|---|---:|---:|---:|---:|
| [witness](raw/chance8-witness.json) | 246/246 | 48 | 11 | 97.90% |
| [1m](raw/chance8-1m.json) | 153/246 | 43 | 7 | 61.34% |
| [4m](raw/chance8-4m.json) | 183/246 | 50 | 11 | 74.14% |
| [10m](raw/chance8-10m.json) | 195/246 | 58 | 8 | 78.62% |
同一张仍未抽取的牌，其位置在这项试验中固定。上节重排余牌的结果须单独解释。

### 相同对局种子下的两次训练

每个训练种子各有 224 对机会、448 局换边。计算均值的区间时，每次在同一牌组配对中重抽机会种子，同时保留两个训练种子及其两次换边。区间只反映固定这两对权重后的对局抽样不确定性。

| 对照 | 两个训练种子的处理组得分 | 固定两组权重的均值及 95% 区间 |
|---|---:|---:|
| [场上位置](raw/replicated-arenas.json) | 51.1%、50.0% | 50.6%（48.2%–52.9%） |
| [训练时过滤已取消融合](raw/replicated-arenas.json) | 36.9%、54.2% | 45.6%（43.4%–47.8%） |

### 普通对局实测的战术监督

按公开条件，从敌方血量不超过 10 的主阶段取每局至多两个决策。每个合法首着分别搜索最多 320 次原生转换并保留未决标志。已找到无需未来随机数、没有指定摸牌等事件的赢路才用于正监督；这项筛选仍未覆盖所有隐藏条件。其余局面约束模型接近原策略。实验只拟合最后候选激活上的 256 个系数，主干和价值头冻结。此方法采用一次搜索示范及行为拟合；完整 Expert Iteration 还会将改进策略回馈搜索。[原方法](https://proceedings.neurips.cc/paper/2017/hash/d8e1344e27a5b08cdfd5d027d9b8d6de-Abstract.html) · [预登记](raw/tactical-distillation-design.json)

| 分割 | 普通开局 | 抽取的决策 | 示范可赢 | 通过筛选 | 已穷尽无解 | 上限内未决 |
|---|---:|---:|---:|---:|---:|---:|
| [train](raw/tactical-teacher-train.json) | 784 | 1416 | 699 | 677 | 573 | 144 |
| [development](raw/tactical-teacher-development.json) | 196 | 348 | 185 | 177 | 138 | 25 |
| [heldout](raw/tactical-teacher-heldout.json) | 392 | 680 | 343 | 330 | 261 | 76 |
以独立开发集选择第 6 轮，开发目标由 0.0978 到 0.0829。冻结主干共学习 256 个附加系数，权重重新加载后前向结果逐位一致。[模型和选轮数记录](raw/tactical-residual-fit.json)

两个策略分别在同一局面实际行动至交回合或最多八次命令。区间在牌组内按原正常对局的机会种子聚类，保留同一对局中的多个局面。

| 范围 | 父模型完成 | 加读出完成 | 配对变化及 95% 区间 |
|---|---:|---:|---:|
| [new_positive](raw/tactical-residual-evaluation.json) | 326/343 | 324/343 | -0.58 个百分点（-1.46 至 +0.00） |
| [new_all](raw/tactical-residual-evaluation.json) | 333/680 | 331/680 | -0.29 个百分点（-0.74 至 +0.00） |
| [new_no_proved_four_command_win](raw/tactical-residual-evaluation.json) | 7/337 | 7/337 | +0.00 个百分点（+0.00 至 +0.00） |
| [archived_mixed](raw/tactical-residual-evaluation.json) | 195/246 | 193/246 | -0.81 个百分点（-2.04 至 +0.00） |
不按血量或战术筛选的完整对局，对同一个固定控场对手分别完成 448 局，父模型 77.9%、新读出 78.1%，变化 +0.22 个百分点（95% 区间 -0.45 至 +0.89）。[父模型](raw/tactical-baseline-vs-board.json) · [训练后的读出](raw/tactical-residual-vs-board.json)

对融合训练对照再做部署诊断。每个训练种子、每个条件各 224 局，对同一组权重分别启用谁的重复菜单过滤。所有分数从经过过滤训练的一方看。

| 训练种子 | 两方均关闭 | 仅该方开启 | 仅控制方开启 | 两方均开启 |
|---|---:|---:|---:|---:|
| [191](raw/fusion-factorial-191.json) | 36.8% | 36.6% | 35.5% | 35.3% |
| [307](raw/fusion-factorial-307.json) | 54.9% | 55.1% | 55.1% | 55.4% |

### 全新初始化的首个百万决策

独立 replica-647-vs-init 在修正后的 r65 从随机初始化起训练 1,048,576 决策，对自身的冻结初始策略得分 100.0%（224 局，95% 区间 100.0%–100.0%）。[原始对局](raw/swb-research-1209-232350/results/replica-647-vs-init.json)
独立 replica-983-vs-init 在修正后的 r65 从随机初始化起训练 1,048,576 决策，对自身的冻结初始策略得分 100.0%（224 局，95% 区间 100.0%–100.0%）。[原始对局](raw/swb-research-1209-232350/results/replica-983-vs-init.json)

种子 647 用独立的 224 个完整对局面对相同固定控场。初始得分 0.00%，训练后 66.96%，同一开局的配对变化为 +66.96 个百分点（+62.95 至 +70.98）。[逐座位与开局](raw/seed-replica-647-board-change.json)

种子 983 用独立的 224 个完整对局面对相同固定控场。初始得分 0.00%，训练后 72.10%，同一开局的配对变化为 +72.10 个百分点（+67.86 至 +76.34）。[逐座位与开局](raw/seed-replica-983-board-change.json)

为测量接近实战的相对强度，两份学习策略分别对同一份历史 Small 1M，用修订后的 v9、独立开局和相同座位分配再打一次，也安排两份策略直接对战。每个协议 224 局。这里的估计区间只覆盖开局抽样。[冻结对手与预先记录的赛程](raw/replica-strength-design.json)

| 对战 | 左方得分 | 配对 95% 区间 |
|---|---:|---:|
| [647 对历史 1M](raw/independent-strength-647.json) | 50.00% | 45.76%–54.69% |
| [983 对历史 1M](raw/independent-strength-983.json) | 50.00% | 45.98%–54.24% |

面对同一历史对手，同开局下 983 相对 647 的得分差为 +0.00 个百分点（-5.36 至 +5.58）。两次独立初始化可揭示这两条轨迹之间的差异；10M 多训练种子的结果仍需要另测。[逐机会配对](raw/replica-strength.json)

训练种子 191 的两臂在前 14 次更新中，已记录的优化与环境指标逐项相同。第一次有资格过滤是在控制组第 15 次更新；最终控制组重复选回已取消的融合 4,714 次，过滤训练组 0 次。减少重复后自博弈采到的对局和参数轨迹随之变化。[按更新对齐的原始诊断](raw/fusion-training-divergence.json)

训练种子 307 的两臂在前 3 次更新中，已记录的优化与环境指标逐项相同。第一次有资格过滤是在控制组第 4 次更新；最终控制组重复选回已取消的融合 5,977 次，过滤训练组 0 次。减少重复后自博弈采到的对局和参数轨迹随之变化。[按更新对齐的原始诊断](raw/fusion-training-divergence.json)

相同冻结模型在本地 CUDA FP32 做了独立部署复验。两边均按分数取合法动作，双方座位和随机种子保持一致。CPU 使用缓存及 56 局批次，GPU 采用 224 局批次，耗时包含各自的实际评测循环。[先行记录的协议](raw/replica-deployment-design.json) · [配对归档](raw/replica-deployment.json)

| 左方／右方 | GPU 得分 | GPU 用时（秒） | 与 CPU 终局得分不同的局数 |
|---|---:|---:|---:|
| [647／983](raw/replica-cuda-647-vs-983.json) | 46.65% | 115.4 | 尚无对应 CPU 完整表 |
| [983／历史 1M](raw/replica-cuda-983.json) | 50.00% | 114.7 | 0 / 224 |
| [647／历史 1M](raw/replica-cuda-647.json) | 50.00% | 199.8 | 0 / 224 |

### 同一个玩家视角的多个入口

同一个玩家、同一个模拟种子、相同的可见历史。原生 live_view 却能区分 593/1240 对正常对局变体，还能区分 8/8 对被秘密融合的材料。572 对来自把初始清单的录入次序直接导出，21 对来自墓场和已展示牌里的私密爆牌。修订后两批都降为零（正常组 0/1240）。搜索重建保留未知张数、墓场位置和可证明的手牌身份。训练行动者使用独立的打包输入。[普通对局前](raw/live-export-history-before.json) · [普通对局后](raw/live-export-history-after.json) · [融合前](raw/live-export-before.json) · [融合后](raw/live-export-after.json)

在这版构建上重跑 66 项 Rust、71 项原生 Python、15 项训练回归，卡牌验收 156 张／270 场景／732 次执行；1,001 局双入口合计 94,521 个决策。同一时机未开启公开历史记录时，未知库存不会从真实牌库补全。新格式的导入可以保留显式给出的保证张数。[验收和补丁](raw/live82-validation.json)

若普通客户端也向对手显示爆掉的牌名，1219/1,240 对样本仍然具有相同历史。所有 572 对己方牌序样本保留，原路线在 10 对中的真实失败仍可重现。官方资料说明九张上限；对手的实际显示仍缺配对录像。[更强披露实验](raw/burn-visibility-sensitivity.json) · [官方战斗说明](https://shadowverse-wb.com/en/system/cardbattle/battle/)

### 换牌张数可以提供多少新信息

392 个正常开局视角分别改变对手的 16 种换法，共 6,272 条真实分支。旧审计、v8 和决定方的合法掩码在同一视角内完全相同。实战攻略使用换牌张数推测对方起手；本实验明确约定只有双方确认后才告知张数。客户端显示时点仍需普通对局双视角核对。[旧输入](raw/redraw-count-before.json) · [实战资料](https://note.com/namipika_svwb/n/n57eaa9962e61?hl=en)

使用 1,568 个起手拟合预测，在 3,136 个独立起手、50,176 个真实换牌分支上结算。下表预测对手换后是否留有印刷费用不超过二的随从。Brier 误差越低越好。终局项使用同一分支双方继续固定控场策略所得的真实胜负。[估计方法、全部职业与计数](raw/redraw-count-prediction.json)

| 对手换牌策略 | 只给对手职业 | 并给张数 | 手牌误差减少（95% 配对区间） | 终局误差减少 |
|---|---:|---:|---:|---:|
| 均匀选择子集 | 0.19730 | 0.19740 | -0.00010（-0.00019 至 -0.00000） | -0.00012 |
| 固定控场 | 0.13846 | 0.13845 | +0.00001（-0.00105 至 +0.00101） | -0.00067 |
| 只保留低费随从 | 0.09395 | 0.07286 | +0.02109（+0.01806 至 +0.02444） | -0.00062 |
| Small 10M 最高分 | 0.15247 | 0.15136 | +0.00112（-0.00029 至 +0.00256） | -0.00096 |
| Small 10M 采样 | 0.16448 | 0.16371 | +0.00077（+0.00036 至 +0.00118） | -0.00035 |

可选 v9 保留 v8 原来的 3,172 字节，增加两字节，区分未知和已知换零至四张。两个入口在 1,001 局／94,521 步逐字相同。旧 v8 轨迹摘要、座位、掩码和终局奖励均与修订前相同。已默认训练的 Small 未接入该可选字段。[双方确认、导入与重置的测试](raw/pov9-validation.json) · [原生双接口](raw/pov9-parity.json) · [换牌子集](raw/redraw-count-after.json)

### 谁可以知道对手打开过融合菜单

从 8 个合法开局出发，让持牌方直接结束回合，或额外打开、取消秘密融合菜单 31 次再结束。对手在全部 496 个额外命令上都没有收到新事件。轮回对手时，其整段可见历史、真实输入、掩码、候选动作语义逐项相同。旧的非行动者观测在 8/8 个开局能通过全局阶段字节识别菜单。修订后为 0/8，持牌方仍可见并选择材料，确认后手牌数照常公开。原 PPO 只读取决策方。修订保留原大小与行动方轨迹哈希，重跑 66 个 Rust、76 个原生 Python、15 个训练测试及 156 张／270 场景／732 次卡牌执行。[修订前](raw/pov9-private-menu-before.json) · [修订后](raw/pov91-private-menu.json) · [完整验收](raw/pov91-validation.json) · [可应用补丁](engine/pov-v91/manifest.json)

另一个泄露只需错误地选择历史窗口的时钟。按最近 60 个引擎命令驱逐事件，哪怕先过滤掉所有私密载荷，对手依然能在 8/8 个相同信息集里区分这两条路径。按对手实际收到的披露事件推进窗口，两条历史在 8/8 中完全一致。复用带状态的策略、搜索和轨迹导出时，同样需要按接收者自己的信息更新。[真实合法命令重放](private_menu_clock.py)

### 客户端能回查多少信息

官方帮助区分最近 60 个行动的客户端日志、双方已使用卡、双方已破坏卡和部分能力的统计页。另用 132 个留出正常对局检验复苏(2)的 1,735 次机会。下表是只保留对应历史后执行卡面规则，与完整历史相比产生不同随机分布的次数。客户端行动的粒度仍需界面实测。[官方帮助](https://shadowverse-wb.com/en/help/) · [正式栏目与内容哈希](raw/official-history-contract.json) · [逐机会结果](raw/official-history-window.json)

| 保留的信息 | 产生不同分布的机会 |
|---|---:|
| 24 个披露事件 | 761 / 1,735 |
| 60 个披露事件 | 466 / 1,735 |
| 128 个披露事件 | 253 / 1,735 |
| 256 个披露事件 | 95 / 1,735 |
| 60 个引擎命令跨度内的披露事件 | 141 / 1,735 |
| 完整可见历史 | 0 / 1,735 |

把预测继续推进到实际出牌。对手固定保留全部低费随从，双方其余行动沿用同一控场策略。在开场前六个半回合，观察者首次有两种不同牌名可正常打出时，按每个首着打到真实终局。留出 3,136 次开局中有 2,934 次符合条件、7,410 条真实续局。读出相对强的换牌信号后，对相同机会的终局得分差为 -0.20 个百分点（95% 区间 -1.09 至 +0.65）。两组实际选择不同的有 1001 次，改变终局得分 186 次。该检验只覆盖约定行为和早期普通出牌。[预登记](raw/redraw-response-design.json) · [逐局首着与胜负](raw/redraw-response-results.json)

使用 v9 重新载入两个读出的权重，独立重放留出集中两套选择涉及的 3,935 条不同续局、387,135 个决策，并在 2,934 个根局面核验每一座位的换牌字段。结算与原始数据有 0 处不一致。[复核记录](raw/redraw-response-verification.json)

再从普通开局中选出原固定续局曾对首着敏感的 128 个机会，构造两条完整旧视角和所有合法动作含义都相同的历史。在 320 个满足“旧视角相同、公开换牌张数不同”的对照中，26 个根局面在发现时随机流下出现互斥最佳首着。预定取最先入选的 6 个，各以等权两世界和 32 条新随机流拟合首着，再在每个世界 128 条留出随机流逐个结算候选首着。合计 3,840 条留出终局。可见组减盲组等权平均 -0.26 个百分点。逐根区间均覆盖零，原随机流下的动作冲突不足以证明预期胜率增加。这里改变了换牌信号与暗手的条件联系，结果只适用于指定两世界先验和后续策略。[搜索、预登记和两世界收益矩阵](raw/redraw-information-game.json)

### 实战可知牌与真实区域逐项核对

另起 196 对普通对局；一份记录玩家知识，另一份关闭历史记录，双方始终执行相同的 17,830 个合法命令。在两个观察者、两个持有者及两种记录模式下核对了 49,672 个区域视角。所有明示的 26,912 份手牌和 333,237 份牌库身份保证均可在相应实物区找到。9,748 个未知墓场位置保留了可见张数。重复观察同一张实体会重复计数；这里检验已公布保证的正确性，不能证明知识推理完备。[种子、口径与哈希](raw/live-zone-guarantees.json)

### 保留普通打法后，公开时钟还能学到多少

保留父策略，分别训练可见或遮挡阶段的同规模小头。训练同时使用 3,136 个普通局面约束动作分布，按独立开发集选正则强度。另一批 768 个真实残局窗口内，父模型完成当回合斩杀 0 次，遮挡组 74 次，可见组 448 次。可见组相对遮挡组提高 48.70 个百分点（按局面配对的 95% 区间 43.10 至 53.91）。未在该窗口取胜的样本还可能在之后获胜。[协议](raw/clock-rehearsal-design.json) · [三组逐局与权重](raw/clock-rehearsal-results.json)

三套策略又各打 448 局同开局换边的普通完整对局，对手固定控场。父模型得分 82.25%，遮挡组 81.70%，可见组 83.48%。可见组相对父模型 +1.23 个百分点，95% 区间 -0.56 至 +3.01。比较对象、正常局面开发种子和评测种子均可复查。[普通终局与区间](raw/clock-rehearsal-transfer.json)

使用另外的正常开局，对冻结的 Small-1M 策略各打 224 局，可见组和父模型得分分别为 63.39% 和 62.95%，配对差 +0.45 个百分点，95% 区间 -2.90 至 +3.35。[冻结对手核查](raw/clock-rehearsal-frozen-opponents.json)

使用另外的正常开局，对冻结的 Small-10M 策略各打 224 局，可见组和父模型得分分别为 49.78% 和 50.00%，配对差 -0.22 个百分点，95% 区间 -2.68 至 +2.23。[冻结对手核查](raw/clock-rehearsal-frozen-opponents.json)

### 同规模 GRU、有限历史与公开规则登记

重放原始独立牌局，逐字复原 668 局中的 8,902 个能正常打出复苏(2)牌的机会。从完整的本人可见事件计算公开死亡记录，另一侧从原生打包输入解码登记表。登记表在 8,902 个机会重构出相同的规则分布。若先截取最近 24 个事件，再执行相同规则，3,712 次得到不同分布。每个机会平均已公开 174.7 条事件，平均只有 4.72 次己方随从被破坏，与该问题直接相关。[输入、标签与哈希](raw/recurrent-rule-bank.json)

同一套复苏(2)目标按整局拆成 5,360 个训练、1,807 个开发、1,735 个留出机会。两套同规模 GRU 分别读近期、完整的己方死亡流。以相同的三个初始化和训练顺序拟合，另训练无循环的计数池化读出；零参数读出直接应用公开规则。交叉熵包含随机复苏身份的固有熵 0.1063，越低越好。下面的数字来自留出的 132 局。[训练协议](raw/recurrent-rule-design.json) · [逐种子结果、权重哈希与配对区间](raw/recurrent-rule-results.json)

| 输入与读出 | 参数 | 全部机会平均交叉熵 | 合法候选非空的总变差 |
|---|---:|---:|---:|
| 最近 24 个披露事件，循环读出 | 23,552 | 1.1511 | 0.5278 |
| 完整公开死亡流，循环读出 | 23,552 | 0.1403 | 0.0198 |
| 公开死亡计数，无循环学习读出 | 23,792 | 0.1402 | 0.0104 |
| 公开登记表，直接执行规则 | 0 | 0.1063 | 0.0000 |

相同循环架构读取完整流后，交叉熵差为 -1.0108（按牌局重抽的 95% 区间 -1.1244 至 -0.9047）。这个任务有精确的公开充分统计量。是否需要循环状态处理其他牌和对手推断，仍须检验各自的决策任务。

### 真实出牌先后能否改善未知手牌预测

目标是从对手剩余的未知手牌里随机选一张，预测其身份。所有读出均可看到职业、公开区域、已知手牌、最近出牌计数与整局出牌计数；相同网络另外接收首符号、按身份排序的出牌流或真实先后的出牌流。排序组和时间顺序组接收同一批真实出牌且每个身份的次数完全相同。按整局留出并配对估计每张未知牌的平均交叉熵。独立的小型 4M 策略通过保存的实际动作序列重放。[预登记](raw/hidden-hand-sequence-design.json) · [完整测量与权重哈希](raw/hidden-hand-sequence-results.json)

| 训练行为 → 留出行为 | 未知牌槽 | 只给计数 | 同牌排序 | 原时间顺序 | 原顺序减排序，95% 区间 |
|---|---:|---:|---:|---:|---:|
| 控场 → 控场 | 16,279 | 2.6008 | 2.5978 | 2.5985 | +0.0007（-0.0013 至 +0.0028） |
| 控场 → 均匀 | 22,356 | 2.8725 | 2.8767 | 2.8791 | +0.0024（-0.0003 至 +0.0051） |
| 控场 → 冻结 Small 4M | 27,591 | 2.8537 | 2.8508 | 2.8490 | -0.0019（-0.0040 至 +0.0002） |
| 均匀 → 控场 | 16,279 | 2.8297 | 2.8430 | 2.8327 | -0.0104（-0.0134 至 -0.0074） |
| 均匀 → 均匀 | 22,356 | 2.7366 | 2.7359 | 2.7365 | +0.0005（-0.0015 至 +0.0026） |
| 均匀 → 冻结 Small 4M | 27,591 | 2.7638 | 2.7668 | 2.7633 | -0.0035（-0.0055 至 -0.0017） |

区间按职业对内的整局种子重抽，以未知牌槽数加权。网络在训练行为的开发集选训练轮数。隐藏手牌只用于目标；模型的输出是每个身份的边际概率，整手联合分布和这种预测对胜率的作用仍待验证。

### 牌型估计怎样尊重开局先验

在每一对可见起手完全相同的复仇者构筑中，实验等权选择两副牌。开局理论 Brier 误差为 0.25。通过 PPO 训练的牌型头在开局仍给出过强偏好，误差 0.2713。保存自己的开局输出，在之后的对数几率中扣除这项偏置，并在需要时加回赛制先验，便可让开场预测精确等于先验。另在独立拟合种子上估计斜率与截距，保留整局对照组测试。[事先固定的比较](raw/auxiliary-prior-design.json) · [0.1、0.5、0.9 三档先验与跨对手读出](raw/auxiliary-prior-calibration.json)

| 开局后，同分布留出 | 原辅助头 Brier | 扣除开局偏置 | 再用独立数据校准 |
|---|---:|---:|---:|
| 均匀 | 0.1877 | 0.1811 | 0.1579 |
| 控场 | 0.1107 | 0.1086 | 0.0896 |

三档先验通过对同一批可达世界按已知权重重新加权得到。这个实验使用冻结的辅助输出，策略不读取校准结果；天梯牌型频率、跨职业迁移与把信念反馈到出牌后的收益尚需单独验证。

#### 学会识别牌表以后，出牌实际怎样改变

同一对训练权重直接换边 448 局，带辅助任务一方得分 52.12%（48.88%–55.47%）。再把两份权重放入同一套既有 v6.2 评测，逐开局比较。下表报告各自对同一固定对手的得分差。直接对战使用修订规则，两批结果分别统计。[逐项配对、规则版本与模型摘要](raw/belief-strategy-transfer.json)

| 固定对手机会 | 局数 | 控制组 | 辅助组 | 配对差，百分点（95% 区间） |
|---|---:|---:|---:|---:|
| 七副牌组的控场对手 | 224 | 78.57% | 77.90% | -0.67（-5.13 至 +4.02） |
| 纯复仇者构筑 | 112 | 79.91% | 85.27% | +5.36（-0.89 至 +11.61） |
| 未见复仇者混合构筑 | 224 | 86.83% | 89.73% | +2.90（-2.46 至 +7.59） |

240 道固定战术题中，新解出 38 道，原来解得出而现在失败的有 19 道。收益集中在先用最小随从交换（净增 16）和先移除守护（净增 12）；保留稀缺费用（净减 11）与选择安全伤害来源（净减 6）出现退步。这些是题库计数。训练种子与构筑分布仍限制结论外推。

### 等累计经验的 Tiny 与 Small 直接对战

统计 Small 的得分。各里程碑双方累计引擎决策数完全相同。每个协议 224 局，职业对及开局种子配平并换边，双方运行相同的最新规则。两条既有训练路线的批大小、观测、精度与优化节奏不同，结果只比较这两份实际策略。[预登记](raw/matched-scale-design.json) · [逐协议收据](raw/matched-scale-results.json)

| 累计决策／方 | 双方最高分 | 双方从策略采样 |
|---:|---:|---:|
| 1,048,576 | [53.8%（49.6%–58.3%）](raw/matched-scale-1M-greedy.json) | [51.3%（46.9%–55.8%）](raw/matched-scale-1M-sampled.json) |
| 6,029,312 | [52.5%（48.9%–56.2%）](raw/matched-scale-6M-greedy.json) | [50.7%（46.2%–55.1%）](raw/matched-scale-6M-sampled.json) |
| 8,126,464 | [55.1%（50.4%–59.6%）](raw/matched-scale-8M-greedy.json) | [56.5%（52.2%–60.7%）](raw/matched-scale-8M-sampled.json) |

在 8,126,464 个引擎决策时，Small 与 Tiny 的累计学习方决策分别为 7,366,960 和 7,327,781，完成 98,275 与 102,963 局。Small 做了 31,744 次实际 AdamW 更新，Tiny 做了 126,976 次。Tiny 使用 128 minibatch，Small 为 512，每个样本的 PPO 轮数同为 2。这比单写“两边环境步数相同”更准确。数值已追溯到实际恢复的父检查点，并与两份存盘优化器的计数及对战权重哈希交叉核对。[经验量和更新量](raw/matched-scale-budgets.json)

### 胜率对评测牌组分布有多敏感

七副牌组中有两副复仇者，合计六个职业。原排程给 28 个无序对阵相同权重，双方使用同一套牌的比例为 25%。如果双方分别从七套牌中等概率取牌，该比例为 1/7。保留双方换边与同一个机会种子，对每个实际结果重加权。[四组原始比赛、权重与区间](raw/arena-population.json)

| 10M 的对手及出牌方式 | 原排程 | 七套牌独立等权 | 六个已覆盖职业独立等权 |
|---|---:|---:|---:|
| 1M，最高分 | 65.62% | 66.07% | 65.89% |
| 1M，双边采样 | 61.61% | 61.22% | 60.59% |
| 6M，最高分 | 54.58% | 54.34% | 54.56% |
| 8M，最高分 | 50.67% | 50.26% | 51.61% |

比赛权重改变后，10M 相对 1M 的整体优势保持，10M 相对 8M 的区间仍跨过 50%。按己方牌组拆开，10M 用巫师对均匀分布的 1M 对手，最高分选择仅得 23.21%，采样为 32.14%。这个绝对得分同时受牌组强度和对手影响。让 1M、10M 在相同开局分别对同一控场对手，巫师得分的估计变化在两套最高分开局为 +7.1、−5.4 个百分点，在采样组为 +14.3 个百分点，三组同时区间均跨零。七套以外的构筑及天梯分布仍需独立评测。

同一 10M 对 8M 的 448 局估得标准误差 1.67 个百分点。按这批机会种子的组内方差作正态近似，检出 2 个百分点差异（双侧 5%、80% 功效）需要每个无序对阵约 45 个新机会、两座位共 2,520 局；仅要求区间半宽约 2 个百分点约需 1,232 局。若训练种子本身有变异，还要增加独立训练次数。[估计量与 2／3／5 个百分点规划](raw/arena-precision.json)

又在修订规则上固定对手为同一份 1M 权重，只更换操控巫师的模型。七副对手牌等权，各 12 个新机会种子，巫师同时在两个物理座位测试。各 168 局，1M 操控巫师得分 20.24%，10M 得分 21.43%，配对变化 +1.19 个百分点（95% 区间 -4.46 至 +6.85）。额外 12 条相同策略重复轨迹的逐步动作摘要完全一致。巫师因先前拆分结果而选中；这些新机会独立于用来挑选它的数据。[先行登记](raw/runecraft-progress-design.json) · [逐局结果](raw/runecraft-progress.json)

### 10M 检查点怎样迁移到修订规则

读取正式 10M 检查点，原 v4b 引擎重放 97,687 个在途命令，在 98,199 个决策边界保存对照。原批量根摘要完全重现，512 个单局入口在最终观测、掩码和行动方上逐一等于原批入口。AdamW 的 6,204,930 个一阶矩和等量二阶矩全为有限数，逐参数优化步数 39,072；冻结对手池与 CUDA 随机状态均在归档内。[原版本重建](raw/resume-10m-training.json)

在修订后的 v9 引擎重放原命令并要求原 v4 输入宽度，511/512 局命令仍可走完，只有 170/512 个最终视角、掩码和座位完全匹配。露莉亚在修订后受击被破坏。原局稍后要求第 4 个场位的妖精攻击，修订局面的妖精已移到第 3 个场位，旧命令不合法。新规则训练应另起状态轨迹。[逐边界比较](raw/resume-10m-migration.json) · [修订前实际攻击](raw/resume-10m-witness-prior.json) · [修订后实际攻击](raw/resume-10m-witness-updated.json)

训练器支持用同一小模型权重从修订引擎重新开局。16 个新环境的初始模型张量逐项相等，优化器、历史对手和局中命令从空开始。CPU FP32 实跑 384 个新增决策、24 个 AdamW 更新，断点前后与相同新局连续训练的权重、优化器与牌局摘要完全相同。新写出的检查点绑定可跨平台复核的规则源摘要；修改规则后直接续旧局会提前报错。严格续训同版本仍可用原 10M 检查点。[正式入口与负对照](raw/migration-10m-v9-qualification.json)

还在本地 NVIDIA GeForce RTX 3050 4GB Laptop GPU 上用原生 v4b 从原 T4 的完整检查点恢复。保持 512 环境 × 16 步、两轮 PPO、512 minibatch 的原配置，新增 8,192 个决策、32 次参数更新、88 局终局，得到累计 10,010,624 决策的新检查点。这一个更新只验证跨设备续训；不同 CUDA 栈的逐位等价另当检验。[恢复与独立检查点](raw/cross-gpu-restoration.json)

非行动者融合菜单修订后，另外以相同的真实 10M 权重完成 v9.1 迁移。16 个新局，384 个新增决策、24 次 AdamW，CPU 拆段和连续训练仍逐项相等。热启动、同版本严格续训及跨来源拒绝都有收据。[v9.1 迁移](raw/migration-10m-v91-qualification.json) · [可直接续训的检查点](raw/migration-10m-v91-resumed/update-0000003.pt)

### 最新规则的正式批量在本机能否训练

在 RTX 3050 4 GB 上从同一份 10M 权重开新局。每组短测实际执行 512 环境 × 16 步、两轮 PPO、512 minibatch，共三次 rollout 更新。首轮预热，表中吞吐只计后两轮的 16,384 个决策和 64 次成功 AdamW。两个网络分别使用原模型投影和额外的公开场上时钟读出；全部运行在同一份 v9.1 原生引擎。[先行定义的硬件与调度](raw/current-batch-design.json) · [原始计时与检查点](raw/current-batch-results.json)

| 种子 | 读出 | 完整 PPO 决策/秒 | 峰值显存 GiB | 测量期完成局数 |
|---|---|---:|---:|---:|
| 1531 | [原模型投影](raw/current-batch-1531-none/summary.json) | 431.4 | 2.92 | 25 |
| 1531 | [公开场上时钟](raw/current-batch-1531-visible/summary.json) | 418.2 | 2.93 | 25 |
| 2203 | [公开场上时钟](raw/current-batch-2203-visible/summary.json) | 423.3 | 2.93 | 24 |
| 2203 | [原模型投影](raw/current-batch-2203-none/summary.json) | 432.5 | 2.92 | 25 |

同一训练种子下，可见时钟网络与原投影的完整更新时间比值为 1.032、1.022。两组从空的历史对手池开局，第一次快照安排在第 64 轮，短测全部采用当前策略自博弈。原 10M 恢复阶段已有冻结对手。这里测到的吞吐须结合各自的工作负载解释。

### 将整段余序纳入信息集

对米乌的同一局面，在 18 张余牌中，有 17 张能通过原始牌表交换，逐一确定其原始物理槽。其余一张保持原位。每种可摸身份另取 24 种完整余序，共 264 种。每种都从正常开局重放，两位玩家各自的完整披露、决定方的合法掩码以及实际选择命令的含义在 107 个边界一致。根局面除己方牌序以外的完整引擎指纹相同，含对手暗手和未来随机流。

按可移动牌的张数加权，包含结束回合的四步搜索给原定序列、只看本方信息的最优策略、看透全部真实世界的上界分别为 48/408、48/408、48/408，均等于 2/17。上一组对 18 张全库存按身份加权，结果为 2/18。两次定义的抽样总体不同，在两者中都只有下一张为斯卡雷特时能赢。正常实战中的后验仍取决于此前换牌和检索等条件。[原始牌表排列、真实抽序及逐首着结果](raw/topdeck-full-tail.json)

### 公开记忆能改变的终局决策

在复仇者的导入残局里，巴别隆城可能将在回合结束时打掉敌方最后 2 血，也可能只回复己方。另一条合法路线用奏绝的独唱献祭这座城，随机打一个敌方随从。若守护被击破，己方可打脸取胜；若没有斩杀，敌方下一步可合法打脸结束游戏。两种城的阶段都从真实入场、策动、倒数和回合结算产生。双方场位、法术和身体数值都在记录里。

交换敌方守护左右位置，在同一批未来随机流实际执行到 2,048 个终局。第三段待发时结束回合赢 512/512，献祭赢 256/512。第二段待发时两者分别赢 0/512 和 256/512。两种阶段等概率、两种打法中择一，旧投影可得 50%，知道公开阶段可得 75%。[四组真实终局](raw/public-clock-decision.json) · [巴别隆城](https://shadowverse-wb.com/en/deck/cardslist/card/?card_id=10703210) · [奏绝的独唱](https://shadowverse-wb.com/en/deck/cardslist/card/?card_id=90074310)

再让己方合法花完 9 PP，在 1 PP 的同输入局面穷举四步内所有合法首着与续着，包括结束回合。由 64 条未来随机流拟定每个观察条件下的行动，在全新 1,024 条随机流冻结执行，每种输入实际评测 4,096 次。本回合内真实斩杀率 v7 为 48.49%，v8 为 75.00%，差 +26.51 个百分点，按共同未来随机流配对的 95% 区间 24.95 至 28.08。两种策略遇到训练树之外输入后调用后备动作共 0 次。这衡量指定残局中公开记忆的决策价值。游戏分布里的出现率及 PPO 增益另行衡量。[全合法搜索](raw/public-clock-all-actions.json) · [冻结后新随机流验收](raw/public-clock-out-of-sample.json)

### 公开时钟进入实际神经策略

冻结 10M 主干，使用 48 对训练、16 对开发与 48 对独立检验的残局布置。各分割的攻击者与非守护敌方随从牌号分开，交换守护位置，并变化生命、身材和回合。双方各训练 5,152 个参数；两臂都能读当前公开在场卡的已有表示，只有可见臂还读场位的公开年龄、时钟阶段和溢出标记。每一次己方决策只看玩家输入。

| 验收项目 | 未适配父模型 | 屏蔽时钟 | 可见时钟 |
|---|---:|---:|---:|
| 四命令内自由行动，实际斩杀 | 0/768 | 310/768 | 512/768 |
| 只在两条预定方案中选一，实际取胜 | 372/768 | 376/768 | 570/768 |
| 四命令后仍在己方回合 | 768/768 | 170/768 | 256/768 |

自由行动的斩杀率提高 26.30 个百分点（按配对布置重抽的 95% 区间 21.61 至 30.86）。第三段可见臂全部直接完成；第二段中仍有可赢的随机命中后没有完成后续攻击，且未在四步内结束的不计胜。此处只计算导入残局上的回报。[预登记](raw/board-clock-readout-design.json) · [逐着轨迹与留出结果](raw/board-clock-learned-decisions.json)

可见和屏蔽两种训练方式都从 10M 加载，经完整三次 PPO 更新与断点 1+2 次更新逐张量对比。模型、优化器、历史对手池、随机状态和游戏状态一致，冻结评估能读取 3,172 字节。[训练与续跑校验](raw/board-clock-policy-qualification.json)

换成普通七套牌，自然开局与固定控场对手每个策略各打 448 局。第三种部署只在自己的公开场上有注册时钟卡时应用可见读出。

| 部署方式 | 父模型 | 学到的策略 | 成对得分差及 95% 区间（百分点） |
|---|---:|---:|---:|
| [屏蔽时钟](raw/board-clock-arena-masked.json) | 79.9% | 28.3% | -51.56（-55.69 至 -47.54） |
| [可见时钟](raw/board-clock-arena-visible.json) | 79.9% | 32.6% | -47.32（-51.56 至 -43.08） |
| [场上有注册卡时启用](raw/board-clock-arena-visible-gated.json) | 79.9% | 79.2% | -0.67（-1.56 至 +0.00） |

本地 RTX 3050 在原先两项训练完成后，以同一起始权重、FP16、64 个并行环境、8 步 horizon 做了 4 组成对的完整 PPO 短测。v8 与 v4b 的每次更新墙钟之比中位数为 1.120；每组记录实际 Adam 次数与显存。T4 的 985.6 决策/秒属于原 10M 主线。[逐对本机实测](raw/board-clock-ppo-profile.json)

第一次战术读出在 330 个有稳定正例的留出根上，分给已证首着的平均概率由 0.8781 升到 0.8788，选最高分落入这些首着的次数均为 290。逐步检查四个退步例，两个分叉后的新首着仍有致胜续着，另两个新首着在四步内已无胜路。[首个分叉重新搜索](raw/tactical-residual-diagnosis.json)

### 首着之后，冻结模型能否实际完成斩杀

用新的 1,568 个训练、392 个开发和 784 个检验开局，从均匀与控场两种轨迹各取每局第一个混合斩杀机会。分别获得 500、119、254 个根。每个合法首着一边搜索四步内是否存在赢法，另一边强制执行该着，再让冻结的 10M 走最多七个命令。两种监督都只训练同一个 256 参数候选评分层。开发集选轮数，留出集只验收。

留出 254 个真实局面中，父模型赢 195 个。全知地为每局挑完第一步就交回父模型，最高可以赢 245 个；即有 50 个失误可只改第一步修复，还有 9 个即使首着最优也无法靠父模型续着完成。[逐首着、逐分支实测](raw/continuation-heldout.json)

| 留出组 | 根数 | 父模型 | 学四步赢路 | 学冻结模型续着 |
|---|---:|---:|---:|---:|
| 全部 | 254 | 195 | 198 | 198 |
| 仅计父模型失败但可改首着 | 50 | 0 | 5 | 4 |
| 仅计父模型原本成功 | 195 | 195 | 193 | 194 |

学冻结续着比父模型多赢 3 个，差 +1.18 个百分点（95% 区间 -0.39 至 +2.94）。两种读出在总分上并列；四步存在性与八步实际续着的监督时限也有差异。保留原 10M 作为部署基线。[预登记](raw/continuation-study-design.json) · [独立检验](raw/continuation-readout-evaluation.json)

在同一验证集将两种教师的时限都设为四步，旧行为数据的八步标签和存在性读出的每个权重均复现。固定续着四步的读出在四步及八步验收分别赢 152/254、199/254；父模型分别赢 148、195。这是复用检验集的探索分析。为避免按这些结果反复选模型，冻结全部读出后再抽下面的独立局面。[同预算、同时限](raw/continuation-horizon-control.json)

1,568 个全新均匀与固定控场开局中找到 481 个混合斩杀。父模型、四步存在性、八步冻结续着、四步冻结续着四者依次完成 373、379、373、375 个。预先固定的四步续着头相对父模型的八步完成率差 +0.42 个百分点，95% 区间 -0.65 至 +1.53。[独立机会和每个首着](raw/continuation-confirm-fresh.json)

两批共 784 个冻结 4M／10M 采样自博弈开局中找到 207 个混合斩杀。父模型、四步存在性、八步冻结续着、四步冻结续着四者依次完成 155、156、158、156 个。预先固定的四步续着头相对父模型的八步完成率差 +0.48 个百分点，95% 区间 -1.00 至 +2.00。[独立机会和每个首着](raw/continuation-confirm-sampled.json)

独立随机初始化 647 的早期训练对固定控场对手从 0.0% 到 67.0%，224 局同机会配对得分差 +67.0 个百分点（+62.9 至 +71.0）。[逐局配对](raw/seed-replica-647-board-change.json)

独立随机初始化 983 的早期训练对固定控场对手从 0.0% 到 72.1%，224 局同机会配对得分差 +72.1 个百分点（+67.9 至 +76.3）。[逐局配对](raw/seed-replica-983-board-change.json)

### 进化后能从对手的手牌推断什么

原七副牌中的巫师带有手持军配团扇的伟丈夫。双方分别把手中印刷费用最高的三张相加，仅己方严格较高时破坏敌方全场随从。给定龙族固定 40 张、四张手牌均匀无放回、己方和为 17，穷举 91,390 种物理起手。有可破坏的妖精时，清场使「对方持有约束的《正义》·伊兰翠」从 27.7% 更新到 6.8%，妖精存活则为 45.6%。同一信号对佐伊的互信息仅 0.0004 bit。敌场为空时，在本引擎的披露约定下不能从进化结果区分比较成功或失败。[官方卡面](https://shadowverse-wb.com/ja/deck/cardslist/card/?card_id=10502120) · [精确后验与对照](raw/hand-comparison.json)
在 6,000 次导入局面实际进化中，相同可见结果内没有泄露具体手牌身份。另从两份未修改的训练牌表正常开局 1,024 次，按预定持牌和出牌策略达成 196 次可辨进化，20 次清场，4 次费用相等且未清场；每次均逐步核对 Game 与 BatchEnv。[正常轨迹](raw/hand-comparison.json)
同一张牌还给出 v6.4 规则下的完整输入反例。第一次进化后玩家亲眼看见妖精是否被破坏。两边随后打同一张清场法术，执行相同的合法菜单动作；第 32 个导航命令后，2,988 字节观测重新完全相同。下一回合，第二张伟丈夫进化前，行动方、全观测及合法掩码仍相同，完整审计仅有历史不同。实际费用分别为 17 对 6、17 对 29，同一进化在两个世界中分别破坏和保留露莉亚。这证明有界输入不能保存所有玩家可用的决策信息。[完整命令与两个结果](raw/comparison-memory.json)
246 个已证实的自然混合斩杀局面上，10M 相对 1M 完成率提高 17.1 个百分点。按原始牌组配对分层，以同一机会种子连同两种生成行为重采样，95% 区间为 [11.0, 23.5]。只衡量已找到的斩杀题。[逐局预测](raw/mixed-lethal-small-10m.json)

### 训练时减少融合菜单重复

| 训练组 | 决策 | 完成对局 | 零奖终局 | 确认回到原局面 | 再选已确认的融合 | 完整 PPO 决策/秒 |
|---|---:|---:|---:|---:|---:|---:|
| [fusion-ppo-191-control](raw/fusion-ppo-191-control/summary.json) | 262,144 | 3,204 | 1 | 4743 | 4714 | 133.7 |
| [fusion-ppo-191-guarded](raw/fusion-ppo-191-guarded/summary.json) | 262,144 | 3,409 | 0 | 17 | 0 | 130.8 |
| [fusion-ppo-307-control](raw/fusion-ppo-307-control/summary.json) | 262,144 | 3,155 | 0 | 5999 | 5977 | 133.7 |
| [fusion-ppo-307-guarded](raw/fusion-ppo-307-guarded/summary.json) | 262,144 | 3,422 | 0 | 17 | 0 | 125.8 |
- fusion-ppo-191-control-board 在 224 局的换边得分 74.3%，区间 70.5%–78.1%。[逐局结果](raw/fusion-ppo-191-control-board.json)
- fusion-ppo-191-direct 在 448 局的换边得分 36.9%，区间 33.6%–40.3%。[逐局结果](raw/fusion-ppo-191-direct.json)
- fusion-ppo-191-guarded-board 在 224 局的换边得分 67.6%，区间 62.9%–72.1%。[逐局结果](raw/fusion-ppo-191-guarded-board.json)
- fusion-ppo-307-control-board 在 224 局的换边得分 72.3%，区间 68.5%–76.1%。[逐局结果](raw/fusion-ppo-307-control-board.json)
- fusion-ppo-307-direct 在 448 局的换边得分 54.2%，区间 50.8%–57.5%。[逐局结果](raw/fusion-ppo-307-direct.json)
- fusion-ppo-307-guarded-board 在 224 局的换边得分 77.2%，区间 72.8%–81.7%。[逐局结果](raw/fusion-ppo-307-guarded-board.json)

### 按回合或按命令折扣终局收益

| 训练组 | 决策 | 完成对局 | 零奖终局 | 确认回到原局面 | 再选已确认的融合 | 完整 PPO 决策/秒 |
|---|---:|---:|---:|---:|---:|---:|
| [clock-ppo-command](raw/clock-ppo-command/summary.json) | 393,216 | 4,632 | 10 | — | — | 126.1 |
| [clock-ppo-turn](raw/clock-ppo-turn/summary.json) | 393,216 | 4,948 | 0 | — | — | 126.8 |
- clock-command-vs-board 在 224 局的换边得分 75.0%，区间 71.2%–78.6%。[逐局结果](raw/clock-command-vs-board.json)
- clock-turn-vs-board 在 224 局的换边得分 72.3%，区间 68.1%–76.3%。[逐局结果](raw/clock-turn-vs-board.json)
- clock-turn-vs-command 在 448 局的换边得分 48.1%，区间 44.9%–51.5%。[逐局结果](raw/clock-turn-vs-command.json)

固定行为下的价值误差以同一批真实终局为目标。误差差为按回合训练减按命令训练，负号表示前者误差更小。

| 行为、己方已开始回合下限 | 按命令折扣 MSE 差 | 按回合折扣 MSE 差 | 未折扣胜负 MSE 差 |
|---|---:|---:|---:|
| uniform-1 | +0.0202 | -0.0263 | -0.0473 |
| uniform-4 | +0.0468 | -0.0129 | -0.0326 |
| uniform-8 | +0.0927 | +0.0592 | +0.0520 |
| board-1 | +0.0090 | -0.0550 | -0.0788 |
| board-4 | +0.0207 | -0.0756 | -0.1023 |
| board-8 | +0.0249 | -0.0220 | -0.0322 |
[按牌组和机会种子配对的区间](raw/clock-value-paired.json)

### 屏障重新赋予与训练引擎的适用范围

在原精灵对皇家牌组的 8 条真实行动轨迹中，露莉亚自带的屏障与米榭儿再次赋予的屏障被旧引擎累加。她连续两次受伤后均存活，且已无抵挡次数时仍显示屏障。修订后她在第一次受伤时失去屏障，第二次受到伤害并被破坏。两个安息的神殿同时给予主战者屏障也只抵挡一次。新规则版通过 65 项 Rust、56 项 Python、1,001 局双入口与 156 卡／270 场景／732 次规则执行。已完成训练沿用各自原版本。[实际分支和原生验收](raw/rules64-validation.json) · [官方术语](https://shadowverse-wb.com/en/help/) · [多次赋予的行为](https://gamewith.net/shadowverse-wb/69078)
均匀策略的 392 局中，旧版有 2 局重复持盾、136 局显示已消耗的随从关键词。新版逐步复核后对应数量均为零。在相同机会与决策随机流下，0 局出现战场身材、单位或主战者生命差异，0 局的最终胜负发生变化。[逐局对照](raw/barrier-exposure-uniform.json)
固定控场的 392 局中，旧版有 2 局重复持盾、147 局显示已消耗的随从关键词。新版逐步复核后对应数量均为零。在相同机会与决策随机流下，1 局出现战场身材、单位或主战者生命差异，0 局的最终胜负发生变化。[逐局对照](raw/barrier-exposure-board.json)

### 正常构筑局中四步以内的混合动作斩杀

从原七副牌的正常均匀和控场局中寻找证据。每个被选局面均已穷尽四步内只攻击的线路，并验证存在一条包含其他动作的当回合取胜线路。模型只读自己的观测，允许自行选用至多八条命令。统计只覆盖实际种子和被选局面。

| 检查点 | 均匀对局中的完整斩杀 | 控场对局中的完整斩杀 | 全体 |
|---|---:|---:|---:|
| [Small 1M](raw/mixed-lethal-small-1m.json) | 89/141（63.1%） | 64/105（61.0%） | 153/246（62.2%） |
| [Small 4M](raw/mixed-lethal-small-4m.json) | 105/141（74.5%） | 78/105（74.3%） | 183/246（74.4%） |
| [Small 10M](raw/mixed-lethal-small-10m.json) | 107/141（75.9%） | 88/105（83.8%） | 195/246（79.3%） |

### 模型在同一个不完全信息残局里学到了什么

枚举了两个隐藏世界的 477 个实际游戏树节点和 198 个终局，并按玩家收到的披露及自己此前的选择合并信息集。两方分别有 19 和 218 个信息集。用序列形式线性规划求零和均衡，对偶值与双方最佳应对均通过 1e−7 复核。以胜负为目标时，打狸猫与打歌利亚的无差异先验为 0.5；按每条引擎命令折扣 0.99 时约为 0.499975；按真正换回合折扣时仍为 0.5。这个残局的阈值移动很小。[数值与检查点](raw/sequence-endgame.json) · [序列形式原始论文](https://doi.org/10.1006/game.1996.0051)

固定模型按温度 1 行动，令了解自己手牌的对手做精确最佳应对。表中的 p 是指定消失法术的假设先验。输入局面完全相同，部署模型并未收到实验者指定的 p。

| 检查点更新 | 首着选狸猫 | p=0.1 胜率下界 | p=0.5 | p=0.9 |
|---|---:|---:|---:|---:|
| 128 | 0.2% | 89.8% | 50.0% | 10.2% |
| 1221 | 96.4% | 12.7% | 49.9% | 87.1% |
知道先验的最优策略分别达到 90%、50%、90%。两个阶段的策略在等先验时均接近 50%，但牌组分布发生偏移时，两者的下界朝相反方向变化。

在均匀采样的 392 场真实构筑局中，从各方首次有选择的常规行动到终局，中位数还需 84 次命令、18 次回合转换。给同一个终局按 γ=0.99 计，从这个时点看到的奖励系数中位数分别为 0.430 和 0.835。这是沿已知轨迹的精确蒙特卡洛标签；真正的 PPO 训练另有 GAE 与价值自举。[逐局口径](raw/discount-exposure-uniform.json)

在Small 4M采样的 392 场真实构筑局中，从各方首次有选择的常规行动到终局，中位数还需 72 次命令、14 次回合转换。给同一个终局按 γ=0.99 计，从这个时点看到的奖励系数中位数分别为 0.485 和 0.869。这是沿已知轨迹的精确蒙特卡洛标签；真正的 PPO 训练另有 GAE 与价值自举。[逐局口径](raw/discount-exposure-small4m.json)

让 1M、4M、10M 冻结策略当真实对手，自行选择两次同名随从攻击并结束回合，在该专门设计的残局里，温度 1 下这两条线路合计概率最多 2.1e-23。已经抵达两条线路之一时，再读取具体顺序，按两种后手牌的终局胜负矩阵计算，三份权重的最佳回应增益最大为 0.0%。真实普通对局里有同名攻击机会，不能据此给这些机会赋予假设示意中的 30 个百分点收益。[条件概率及每步选择](raw/learned-attack-signal.json)

### 单独测第一次换牌对终局的贡献

七副牌全配对、换边和 16 个重复，共 1,568 个真实四卡起手。每个起手的全部 16 个子集都由原生引擎实际走到终局，共 25,088 局，换牌起计执行 2,576,976 条命令。后续双方统一采用同一控场规则。学习方仅能读取起手视角。低费指标是换牌完成时至少保有一张印刷费用不超过 2 的随从，用剩余牌表和无放回分布精确计算。

| 起手策略 | 平均换几张 | 获得低费随从的概率 | 后续统一控场的终局得分 | 相对全保留的成对差及 95% 区间 |
|---|---:|---:|---:|---:|
| [全保留](raw/mulligan-results.json) | 0.00 | 52.6% | 49.4% | 参考点 |
| [全换](raw/mulligan-results.json) | 4.00 | 53.3% | 52.2% | +2.9 pp [+0.4, +5.3] |
| [固定控场](raw/mulligan-results.json) | 1.78 | 66.4% | 49.7% | +0.4 pp [-1.7, +2.4] |
| [Small 1M 最高分](raw/mulligan-results.json) | 1.74 | 54.9% | 50.8% | +1.4 pp [-0.6, +3.4] |
| [Small 4M 最高分](raw/mulligan-results.json) | 2.64 | 63.5% | 51.2% | +1.8 pp [-0.4, +4.1] |
| [Small 10M 最高分](raw/mulligan-results.json) | 2.50 | 64.1% | 51.6% | +2.2 pp [-0.1, +4.5] |
| [Small 10M 采样](raw/mulligan-results.json) | 2.34 | 62.0% | 51.7% | +2.3 pp [+0.4, +4.3] |
只替换开局的最高分决策，把 1M 换成 10M 的差值为 +0.8 个百分点，区间 [-1.2, +2.9]。低费随从获得率的提高并未在这里转化成同等幅度的胜率提高。

另用训练集的全分支终局收益，回归每个换牌子集相对同起手各动作均值的优势。预留 3,136 个全新起手、50,176 局评测，岭回归的开局策略得分 52.5%，相对固定控场换牌 +2.0 个百分点，95% 区间 [+0.6, +3.5]。[训练拆分、保留权重和终局检验](raw/mulligan-ridge.json)
再换一批独立开局，双方的后续策略统一为 Small 10M 取最高分对固定控场，只替换 Small 的第一次换牌选择。588 对开局中有 527 对选择不同；保留 Small 换牌得分 77.6%，采用岭回归换牌得分 77.3%，配对差 -0.3 个百分点，95% 区间 [-2.6, +2.1]。[独立续局转移](raw/mulligan-ridge-transfer.json)

### 训练后段的相邻检查点直接交手

各场使用相同 8 个独立机会种子组、28 种无序牌组对和两个座位。这里检验新增经验量直接带来的对手关系。

| 较晚模型对较早模型 | 胜／平或截／负 | 得分和 95% 区间 |
|---|---:|---:|
| [late-small-10m-vs-6m](raw/late-small-10m-vs-6m.json) | 234/21/193 | 54.6% [51.2%, 57.9%] |
| [late-small-10m-vs-8m](raw/late-small-10m-vs-8m.json) | 216/22/210 | 50.7% [47.5%, 53.8%] |
| [late-small-8m-vs-6m](raw/late-small-8m-vs-6m.json) | 231/23/194 | 54.1% [51.1%, 57.1%] |

### 与持有未见构筑的固定控场对手实战

被测方使用七副熟悉牌组，对面为六种复仇者构筑比例，四个构筑与机会种子，每组换边。共用同一对手、牌表和机会，另列原两副和四种未见混合比例。

| 被测方 | 原牌表得分（局） | 未见构筑得分（局） | 未见构筑相对参考的变化和 95% 区间 |
|---|---:|---:|---:|
| [belief-control](raw/mixed-portal-belief-control.json) | 79.9%（112） | 86.8%（224） | +2.2 pp [-1.3, +6.2] |
| [belief-learned](raw/mixed-portal-belief-learned.json) | 85.3%（112） | 89.7%（224） | +2.9 pp [-2.5, +7.6] |
| [small-10m](raw/mixed-portal-small-10m.json) | 87.5%（112） | 86.4%（224） | +1.8 pp [-2.9, +6.7] |
| [small-1m](raw/mixed-portal-small-1m.json) | 84.8%（112） | 84.6%（224） | 参考点 |

### 训练时采样与部署时取最高分

固定控场对手、开局、座位和机会种子。t0 取最高分合法动作，t1 用独立随机流按策略概率采样。成对差值按牌组分层，包含同一机会上的两个座位。

| 变更 | 旧得分 | 新得分 | 差值及 95% 区间 |
|---|---:|---:|---:|
| [small-1m-t0 → small-1m-t1](raw/deployment-small-1m-t1.json) | 69.9% | 64.7% | -5.1 pp [-9.8, -0.7] |
| [small-10m-t0 → small-10m-t1](raw/deployment-small-10m-t1.json) | 79.9% | 76.1% | -3.8 pp [-8.0, +0.7] |
| [small-1m-t0 → small-10m-t0](raw/deployment-small-10m-t0.json) | 69.9% | 79.9% | +10.0 pp [+4.9, +15.2] |
| [small-1m-t1 → small-10m-t1](raw/deployment-small-10m-t1.json) | 64.7% | 76.1% | +11.4 pp [+6.2, +16.5] |

### 规则记忆、战术与复现

复苏按费用和被破坏随从的出现次数抽样。588 局中有 3,775 次合法出牌涉及这一规则。最近 24 个事件给出的候选分布有 1,542 次与整局历史不同（40.85%）。保留墓场最近 32 条的身份和进入原因后仍有 9 次不同（0.24%）。从公开破坏事件累计的身份次数在 3,775 次查询上均匹配，其中额外检查了 180 次实际召唤。这个比例衡量候选分布；胜率的影响仍待配对实验。[原始记录](raw/reanimation-memory.json)

三个独立 Windows 进程使用相同种子，每次完成 10,001 局、903,805 个决策。对照游戏 API 与批量 API 的轨迹摘要一致。同一 CPU 的短程连续与恢复训练权重逐项相等。两台 T4 在第 64 次更新处交接，重叠日志从第 65 至 99 次更新的九项非计时指标一致，第 100 次起出现分歧。GPU 长程精确复现仍待定位。[引擎轨迹](raw/cross-process-1.json) · [CPU 恢复](raw/resume-equality.json) · [T4 恢复](raw/colab-resume-parity.json)

两局均只发生一次公开战斗死亡，随后各自连续结束回合，己方累计出现 32 次爆牌。再次出牌前，两个旧输入的 2,816 个字节、合法动作和可选分支全部相等。同样的「混沌诅咒」复苏分支却分别召回不屈的剑斗士与铁甲骑士。v5 在双方各保留最多 16 种死亡身份、次数和完整性标识，只增加 140 字节，能在出牌前区分这两局。Game 与 BatchEnv 共用此投影。[反例及实际召唤](raw/reanimation-memory-pair.json)

在 2,354 局、221,480 个决策上，442,960 个双方统计中有 504 次超过 16 个身份，截断标志可见。相同新版二进制上交替测试旧宽度和扩展宽度，批环境步进时间的配对中位比为 1.045。该计时排除神经网络；完整 PPO 训练需另测。[覆盖和计时原始数据](raw/death-encoding-overhead.json)

在 1,470 局实战轨迹中抽取 8,902 个可打出复苏卡的决策。冻结 1M Tiny，用同宽读出头预测复苏身份的概率分布，训练、选轮次和最终评估按整局种子分开。以下为三个读出头种子的测试中位数。[划分与全部分数](raw/rule-probe-results.json)

| 可读信息 | 交叉熵 | 总变差 | 非空复苏池总变差 |
|---|---:|---:|---:|
| 原 Tiny 的全局向量 | 0.897 | 0.399 | 0.446 |
| 加最近 32 条墓场中的死亡记录 | 0.165 | 0.023 | 0.032 |
| 加整局公开死亡次数的有界投影 | 0.161 | 0.020 | 0.029 |

再把敌方领袖设为 1 血，早期死者分别为须臾剑士与铁甲骑士。穷举全部本回合合法延续，同一个 v4 输入对应 17 条斩杀与 0 条斩杀。这直接证明了该投影会丢掉改变战术价值的信息。[完整枚举](raw/value-collision.json)

在同一组 132 局留出牌局、三个读出头种子上，公开死亡统计相对带原因墓场的平均交叉熵差为 -0.0041，按局重抽样区间 [-0.0086, -0.0010]。直接按规则解码时，两种输入分别在 1,735 次中出错 0 次和 2 次。准确编码恢复了稀有战术分支，而在常见复苏局面上的平均增益较小。[分组重抽样](raw/rule-probe-results-paired.json) · [规则解码](raw/rule-decoder-holdout.json)

在同一台 T4 上独立重启进程，恢复后的 3,072 个 FP16 决策有 2/2 种配置达到最终权重、优化器逐张量及环境摘要相等。测试包含默认设置和严格确定性设置，跨实例 BF16 的长程分歧仍单独保留。[同机 CUDA 恢复](raw/swb-research-1209-142453/results/cuda-replay.json)

龙族牌组的佐伊在两个真实结算分支中都使用过一次爆能。对手在同一局面的下一次攻击，分别会造成零伤害或直接获胜。攻击者的 v5 全部 2,956 字节与合法掩码完全相同。v6 按到期时点编码每位主战者的伤害加法项与免疫，多 32 字节；这个反例只改变第 2978 号字节（从 0 起算）。两副 40 张构筑都通过正常验证，起点为导入残局。[完整指令与结果](raw/zoe-v6-constructed.json) · [字段及限制](engine/pov-v6/README.md)

v6 在 1,000 局、94,521 个行动上逐步比对 Game 和 BatchEnv；视角、掩码、决策者和奖励全部一致。另做 1,176 次静态隐藏世界干预，观察者输入和完整披露一致，拥有者正对照全部变化。唯一王者·别西卜连续两次入场获得永久 +2 受伤，三点普通攻击实际结算为五点。[验收收据](raw/v6-validation.json) · [双入口记录](raw/v6-1000-games.json) · [实际卡牌测试](raw/v6-additive.log)

同样看到龙族首回合结束，对方有无两费牌的后验取决于其行动策略。双方都保留全部起手，巫师先手直接结束，龙族此时有 5 张牌。固定牌表中有 12 张两费牌。分别让龙族持有两费牌时以 0%、50%、100% 的概率开启额外 PP，其余情况结束回合。每个条件重放相同的 9,842 个正常开局。条件于观察到结束回合，龙族有两费牌的精确概率依次为 85.1%、74.0%、0.0%；最后一种条件下龙族持有佐伊的概率由 33.8% 上升至 45.9%。这是对已知对手策略的受控实验。训练策略和人类玩家的行动似然仍需估计。[真实行动、样本频率和精确后验](raw/opening-belief-20k.json)

还验证了公开信息中的联合约束。终极之罪·深渊之主把牌堆公开替换为四种牌，张数为 3、3、3、1。对手连续私下抽三张后，观察者能保证的每种牌单独下界均为零，但剩余七张牌共同至少包含三种。即使预先限定这四种牌，单卡下界与牌堆大小容许 120 种计数组合，完整公开历史只容许 16 种。4,000 个引擎种子中这 16 种均出现，此时观察者的完整审计、v6 与掩码只有一种字节签名。此牌在七副训练牌组之外。[闭式分布与逐种抽样](raw/deck-joint-4k.json)

同一检查点在 Windows CPU 上按完全相同的七副牌、机会种子、换边和对手重新评估，并与已完成的 T4 逐局记录比对。终局得分与步数都相同仍不足以证明每个中间动作相同。[配对原始记录](raw/arena-platform-parity.json)

| 复测 | 对局 | 两平台得分均值（T4 / CPU） | 胜负或和局变化 | 步数变化 | 得分和步数均相同 |
|---|---:|---:|---:|---:|---:|
| [remaining-vs-face](raw/platform-cpu-remaining-vs-face.json) | 224 | 87.50% / 87.50% | 0 | 0 | 224 |
| [remaining-vs-initial-deck](raw/platform-cpu-remaining-vs-initial-deck.json) | 224 | 51.34% / 51.34% | 0 | 0 | 224 |

在正常构筑、未经干预的开局中另行统计对手具有正伤害免疫的机会。最近事件判断要求对手最大生命为 1，且最近 24 个事件存在本回合或上回合打出的佐伊。直接攻击免疫目标仍可能触发有益能力。

| 采样策略 | 对局 | 有保护的局 | 决策 | 对手有保护 | 可打脸且有保护 | 实际打脸 | 仅看生命上限的误报 | 看生命与最近事件的漏报 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [small](raw/leader-visits-small.json) | 392 | 0 | 30,626 | 0 | 0 | 0 | 0 | 0 |
| [tiny](raw/leader-visits-tiny.json) | 392 | 2 | 29,807 | 11 | 4 | 2 | 3 | 7 |
| [uniform](raw/leader-visits-uniform.json) | 392 | 16 | 34,914 | 108 | 61 | 13 | 65 | 42 |

另取含龙族或莉洁娜复仇者的 24 个有序牌组对，每对 16 局，观察哪些决策实际能使用主战者伤害修正。这里提高了相关牌组的抽样比重，单独列出。

| 采样策略 | 对局 | 全部决策 | 有多个动作 | 免疫决策 | 永久加伤决策 | 可打脸且目标有永久加伤 |
|---|---:|---:|---:|---:|---:|---:|
| [small](raw/leader-focused-small.json) | 384 | 28,797 | 79.1% | 31 | 204 | 58 |
| [tiny](raw/leader-focused-tiny.json) | 384 | 27,876 | 79.3% | 57 | 167 | 40 |
| [uniform](raw/leader-focused-uniform.json) | 384 | 34,250 | 90.2% | 172 | 474 | 122 |

在同一批真实可攻击主战者的局面中，仅屏蔽对手对应的一个主战者修正字段，再次运行同一策略。下表按局等权，给出读取真实修正时打脸概率的变化，单位为百分点。此干预衡量策略对输入字段的响应。

| 模型 | 公开修正 | 局面数 / 局数 | 打脸概率差 | 逐局重抽区间 | 贪心动作变化数 |
|---|---|---:|---:|---:|---:|
| [leader-masked](raw/effect-leader-masked.json) | immune | 109 / 24 | +0.000 | +0.000 至 +0.000 | 0 |
| [leader-masked](raw/effect-leader-masked.json) | permanent_additive | 122 / 26 | +0.000 | +0.000 至 +0.000 | 0 |
| [leader-visible](raw/effect-leader-visible.json) | immune | 109 / 24 | -0.347 | -0.428 至 -0.263 | 1 |
| [leader-visible](raw/effect-leader-visible.json) | permanent_additive | 122 / 26 | +0.086 | +0.046 至 +0.139 | 0 |

### 场上左右位置会决定哪张牌进入手牌

在 180 对由引擎实际结算的残局中，交换两个随从的位置会改变最后一个手牌空位的归属。来源是同时死亡时按棋盘顺序处理的谢幕曲。交换前后，原始输入保留位置，但原 Tiny 与 Small 的全局表示具有场上置换不变性，实测所有合法动作分数的最大变化只有 4.8e-06。 [规则与结果](raw/board-order-pairs.json) · [冻结输出](raw/board-order-frozen.json)

冻结 1M Tiny 主干，用两个职业、108 对训练、36 对选择检查点、36 对留出检验。对照两组参数形状相同，施加到五个场上位置的可训练向量仅在可见组生效。三次读出初始化在留出集的分类正确率分别为 97.2%、90.3%、90.3%；屏蔽组为 50.0%、50.0%、50.0%。该结论限定于这两类竞争同一手牌槽的互动。完整对局能力另由冻结对手衡量。[逐种子读出](raw/board-order-readout.json)

换成训练策略后，访问局面的分布也会改变。下表在同一组开局种子上抽样双方行动，分母为当前可打出含复苏操作卡的决策。

| 自博弈行动策略 | 总决策 | 可打出 | 实际选择该类卡 | 最近 24 事件出错 | 带原因墓场出错 | v5 出错 |
|---|---:|---:|---:|---:|---:|---:|
| [small-1m](raw/reanimation-visit-small-1m.json) | 16,149 | 863 | 134 | 491 | 0 | 0 |
| [tiny-1m](raw/reanimation-visit-tiny-1m.json) | 15,441 | 707 | 129 | 338 | 0 | 0 |
| [uniform](raw/reanimation-visit-uniform.json) | 17,727 | 1,175 | 188 | 535 | 7 | 0 |

固定残局集由 12 种模板各生成 20 个可解变体。穷举引擎核定七步内当回合取胜的全部首着。按模板等权统计，变体彼此相关。策略采用最高分合法动作，概率质量衡量分给全部制胜首着的概率。

| 检查点 | 制胜首着 | 制胜首着概率质量 | 实现整条斩杀 |
|---|---:|---:|---:|
| [belief-control](raw/stress-belief-control.json) | 71.67% | 74.03% | 59.58% |
| [belief-learned](raw/stress-belief-learned.json) | 74.58% | 71.37% | 67.50% |
| [leader-masked](raw/stress-leader-masked.json) | 76.67% | 77.52% | 61.25% |
| [leader-visible](raw/stress-leader-visible.json) | 63.75% | 68.45% | 47.08% |
| [memory-masked](raw/stress-memory-masked.json) | 52.50% | 56.24% | 40.00% |
| [memory-visible](raw/stress-memory-visible.json) | 58.33% | 67.54% | 41.25% |
| [order-113-masked](raw/stress-order-113-masked.json) | 91.67% | 76.73% | 79.58% |
| [order-113-visible](raw/stress-order-113-visible.json) | 80.00% | 75.99% | 63.33% |
| [order-229-masked](raw/stress-order-229-masked.json) | 73.33% | 80.02% | 56.67% |
| [order-229-visible](raw/stress-order-229-visible.json) | 75.00% | 81.81% | 58.33% |
| [scale-10m](raw/stress-scale-10m.json) | 80.42% | 77.65% | 68.33% |
| [scale-2m](raw/stress-scale-2m.json) | 64.58% | 68.08% | 50.83% |
| [scale-4m](raw/stress-scale-4m.json) | 68.33% | 71.35% | 51.67% |
| [scale-6m](raw/stress-scale-6m.json) | 78.33% | 80.81% | 62.50% |
| [scale-8m](raw/stress-scale-8m.json) | 73.75% | 69.04% | 66.67% |
| [small-0000000](raw/stress-small-0000000.json) | 16.67% | 38.45% | 8.33% |
| [small-0000064](raw/stress-small-0000064.json) | 75.00% | 80.34% | 58.33% |
| [small-0000128](raw/stress-small-0000128.json) | 75.00% | 81.39% | 58.33% |
| [small-0000256](raw/stress-small-0000256.json) | 75.00% | 82.11% | 58.33% |
| [small-0000384](raw/stress-small-0000384.json) | 75.00% | 82.07% | 52.92% |
| [small-0000512](raw/stress-small-0000512.json) | 75.00% | 83.43% | 58.33% |
| [study-initial](raw/stress-study-initial.json) | 75.00% | 81.93% | 58.33% |
| [study-remaining](raw/stress-study-remaining.json) | 75.00% | 78.13% | 58.33% |
| [tiny-0000000](raw/stress-tiny-0000000.json) | 50.42% | 40.97% | 23.75% |
| [tiny-0000128](raw/stress-tiny-0000128.json) | 66.67% | 66.33% | 58.33% |
| [tiny-0000256](raw/stress-tiny-0000256.json) | 74.58% | 74.18% | 58.33% |
| [tiny-0000512](raw/stress-tiny-0000512.json) | 61.25% | 71.71% | 44.58% |
| [tiny-0000768](raw/stress-tiny-0000768.json) | 75.00% | 69.99% | 58.33% |
| [tiny-0001024](raw/stress-tiny-0001024.json) | 55.00% | 52.14% | 42.92% |
| [tiny-extended-2m](raw/stress-tiny-extended-2m.json) | 73.33% | 71.02% | 62.92% |
| [tiny-extended-4m](raw/stress-tiny-extended-4m.json) | 52.50% | 56.62% | 31.25% |
| [tiny-extended-6m](raw/stress-tiny-extended-6m.json) | 58.75% | 64.98% | 43.33% |
| [tiny-extended-8m](raw/stress-tiny-extended-8m.json) | 74.58% | 73.36% | 67.50% |
| [tiny-h0-1m](raw/stress-tiny-h0-1m.json) | 58.33% | 65.72% | 41.67% |

### 从正常对局中找出的当回合斩杀机会

两种固定策略在七副合规牌组上各打 392 局。784 个独立开局中，每局最多取第一个找到真实攻击斩杀线路的局面，共 729 个。每条证据最多四次攻击，另用原引擎从相同局面重放至胜利。每次换策略均从开局重建，逐项核对视角与掩码；策略仍可使用全部合法动作，在八个决策内赢下当回合即记成功。搜索限制与真实隐藏世界可能影响见证，这个分母只衡量已找到机会中的把握率。[机会和重放前缀](raw/natural-attack-opportunities.json)

| 冻结策略 | 全部 | 一次攻击可赢 | 至少两次攻击 | 起始不能直接攻击领袖 |
|---|---:|---:|---:|---:|
| [leader-masked](raw/natural-leader-masked.json) | 728/729 (99.9%) | 346/346 (100.0%) | 382/383 (99.7%) | 27/28 (96.4%) |
| [leader-visible](raw/natural-leader-visible.json) | 714/729 (97.9%) | 346/346 (100.0%) | 368/383 (96.1%) | 25/28 (89.3%) |
| [memory-masked](raw/natural-memory-masked.json) | 723/729 (99.2%) | 346/346 (100.0%) | 377/383 (98.4%) | 22/28 (78.6%) |
| [memory-visible](raw/natural-memory-visible.json) | 712/729 (97.7%) | 344/346 (99.4%) | 368/383 (96.1%) | 23/28 (82.1%) |
| [order-113-masked](raw/natural-order-113-masked.json) | 722/729 (99.0%) | 345/346 (99.7%) | 377/383 (98.4%) | 23/28 (82.1%) |
| [order-113-visible](raw/natural-order-113-visible.json) | 722/729 (99.0%) | 345/346 (99.7%) | 377/383 (98.4%) | 23/28 (82.1%) |
| [order-229-masked](raw/natural-order-229-masked.json) | 722/729 (99.0%) | 346/346 (100.0%) | 376/383 (98.2%) | 24/28 (85.7%) |
| [order-229-visible](raw/natural-order-229-visible.json) | 710/729 (97.4%) | 341/346 (98.6%) | 369/383 (96.3%) | 24/28 (85.7%) |
| [scale-10m](raw/natural-scale-10m.json) | 717/729 (98.4%) | 345/346 (99.7%) | 372/383 (97.1%) | 26/28 (92.9%) |
| [scale-2m](raw/natural-scale-2m.json) | 727/729 (99.7%) | 346/346 (100.0%) | 381/383 (99.5%) | 26/28 (92.9%) |
| [scale-4m](raw/natural-scale-4m.json) | 712/729 (97.7%) | 345/346 (99.7%) | 367/383 (95.8%) | 25/28 (89.3%) |
| [scale-6m](raw/natural-scale-6m.json) | 708/729 (97.1%) | 340/346 (98.3%) | 368/383 (96.1%) | 24/28 (85.7%) |
| [scale-8m](raw/natural-scale-8m.json) | 722/729 (99.0%) | 344/346 (99.4%) | 378/383 (98.7%) | 24/28 (85.7%) |
| [scale-parent](raw/natural-scale-parent.json) | 713/729 (97.8%) | 345/346 (99.7%) | 368/383 (96.1%) | 22/28 (78.6%) |
| [tiny-1m](raw/natural-tiny-1m.json) | 718/729 (98.5%) | 346/346 (100.0%) | 372/383 (97.1%) | 20/28 (71.4%) |
| [tiny-2m](raw/natural-tiny-2m.json) | 707/729 (97.0%) | 344/346 (99.4%) | 363/383 (94.8%) | 21/28 (75.0%) |
| [tiny-4m](raw/natural-tiny-4m.json) | 722/729 (99.0%) | 346/346 (100.0%) | 376/383 (98.2%) | 24/28 (85.7%) |
| [tiny-6m](raw/natural-tiny-6m.json) | 724/729 (99.3%) | 346/346 (100.0%) | 378/383 (98.7%) | 25/28 (89.3%) |
| [tiny-8m](raw/natural-tiny-8m.json) | 721/729 (98.9%) | 345/346 (99.7%) | 376/383 (98.2%) | 25/28 (89.3%) |
| [tiny-init](raw/natural-tiny-init.json) | 336/729 (46.1%) | 185/346 (53.5%) | 151/383 (39.4%) | 8/28 (28.6%) |

### FP16 长训中断与恢复

Small 首次长训在完成第 696 次更新（5,701,632 个决策）后出现非有限梯度范数。最后的完整检查点位于第 672 次更新（5,505,024 个决策）。本地 SHA-256 与分块传输收据一致，802 份模型、冻结对手及优化器张量全部有限。从种子重放 79,188 个动作，复原全部 512 个环境的视角和合法掩码。上次保存时 FP16 损失倍数为 262,144。失败的原始 minibatch 未保存，无法事后唯一确定原因。[恢复收据](raw/small-scale-recovery.json) · [原始错误](raw/swb-research-1209-151913/results/scale-learn.log)
修正后的训练器对有限前向损失、反向溢出的同一 minibatch 降低缩放倍数并重新计算，最多八次。CPU 和 RTX 3050 的定向测试均从 262,144 退到 32,768，产生恰好一次 Adam 更新，参数和一、二阶矩逐项等于低倍数对照；非有限前向或持续非法梯度仍会停止。[测试](test_amp_recovery.py) · [本地测试结果](raw/trainer-amp-suite.log)
T4 续训日志已记录 549 次 PPO 更新、17,568 次实际优化器更新、8 次缩放回退。最近一次更新编号 1221，缩放倍数 131,072.0。[逐次记录](raw/swb-research-1209-170728/results/scale-learn/updates.jsonl)

### 对抗仅使用玩家视角的搜索对手

冻结对手只接收决策方的披露记录、v6 和合法动作。它用公开牌组假设重建简化局面，显式选项、无法重建的领袖修正及合法动作不一致时回退到固定控场规则。七副牌组交叉组成的 49 对隐藏世界中，公开输入、重建和动作全部一致。下表的得分属于左列策略，平局计半分。控场资格测试与模型评测使用独立的机会种子，模型之间使用相同种子。[对手的输入边界](public_search.py) · [隐藏信息测试](raw/public-search-contract.json)

| 被测方 | 局数 | 胜／平／负 | 得分及配对 95% 区间 | 达到评测步数上限 |
|---|---:|---:|---:|---:|
| [board](raw/public-arena-board.json) | 224 | 45/0/179 | 20.1% [16.5%, 23.7%] | 0 |
| [small-10m](raw/public-arena-small-10m.json) | 224 | 123/4/97 | 55.8% [51.3%, 60.3%] | 4 |
| [small-1m](raw/public-arena-small-1m.json) | 224 | 106/2/116 | 47.8% [43.5%, 52.0%] | 2 |
| [small-4m](raw/public-arena-small-4m.json) | 224 | 123/1/100 | 55.1% [50.4%, 59.6%] | 1 |
| [tiny-1m](raw/public-arena-tiny-1m.json) | 224 | 104/0/120 | 46.4% [41.5%, 50.9%] | 0 |
| [tiny-4m](raw/public-arena-tiny-4m.json) | 224 | 101/4/119 | 46.0% [42.0%, 50.2%] | 4 |

### 谁知道对手手里还有什么

修正前，秘密融合一张不同的素材就足以改变对手看到的剩余妖精数。两副合法 40 卡牌组实战生成八对轨迹，修正前八对全部可区分，v6.1 八对全部具有相同的对手审计与输入。两条轨迹都保证手里至少有一张妖精。另在 392 局抽查双方手牌 20,450 次，对照实际私有手牌，12,852 张有保证的卡均存在。普通融合按隐藏手牌槽位处理；官方客户端牌背动画的可追踪程度仍待实机核查。[八对合法开局](raw/fusion-constructed-v61.json) · [双入口及卡牌回归](raw/hand61-validation.json) · [独立手牌核查](raw/hand-bounds-v61.json)

均匀合法行动的 392 局中，共有 36,685 个决策；敌方保证手牌字段在 0 个决策发生变化，整个输入在 57 个决策发生变化。把同一个 Small 4M 的权重分别作用在两种输入上，最高分合法动作变化 0 次。双方实际执行相同动作，沿途决策者、合法掩码、奖励和结束标志均一致。此处衡量覆盖频率及单步响应，未估算胜率影响。[逐局手牌](raw/hand-exposure-uniform.json) · [完整输入与策略](raw/projection-delta-uniform.json)

按 Small 4M 行动分布采样的 392 局中，共有 36,040 个决策；敌方保证手牌字段在 24 个决策发生变化，整个输入在 33 个决策发生变化。把同一个 Small 4M 的权重分别作用在两种输入上，最高分合法动作变化 0 次。双方实际执行相同动作，沿途决策者、合法掩码、奖励和结束标志均一致。此处衡量覆盖频率及单步响应，未估算胜率影响。[逐局手牌](raw/hand-exposure-small4m.json) · [完整输入与策略](raw/projection-delta-small4m.json)

### 玩家无法知道的牌，与玩家可以记住的攻击

在原生引擎中构造两个残局。对手领袖只剩 1 点生命，暗手是可以指定目标消失的「颓废之泪」，或可以打全场 3 点的「圣辉闪烁」。玩家全部披露、模型输入、合法动作相同，却应分别打出潜行的「熟虑的狸猫」或能扛住三点的「激震的歌利亚」。下表逐项搜索至真正胜负；一套双方世界通用的玩家后续策略达到每项上界。[局面、行动和终局见证](raw/belief-endgame-v62.json)

| 首着 | 指定消失 | 全场三点 |
|---|---:|---:|
| 结束回合 | 0 | 0 |
| 熟虑的狸猫 | 1 | 0 |
| 激震的歌利亚 | 0 | 1 |

令 p 为在当前信息集下对指定消失的信念。可实现胜率为 max(p, 1−p)，能偷看暗牌时为 1。等先验时，两者相差整整 50 个百分点。胜率标签可以使用训练时真实终局，部署时的价值估计须对可能的暗牌取条件期望。
第二组残局给对手两个同名、同身材的随从。它们以左后右或右后左各攻击一次，产生同一最终场面和合法动作。旧 v6.1 的全部 2,988 字节也相同；v6.2 在既有事件的两个保留字节写入攻击当时的来源和目标槽位，本例只在偏移 [1466, 1490] 出现差异。相同顺序下，改变对手暗牌仍对玩家完全不可见。以各半先验、对手按暗牌以 80% 概率使用约定顺序为例，记住顺序能达到 80% 胜率，忽略则最多 50%。相关性是实验指定的对手策略；真实自博弈的相关性有待测量。[旧输入](raw/identical-attacker-v61.json) · [新输入及终局](raw/identical-attacker-v62.json)
v6.2 通过 Rust 60 项、Python 52 项，以及第 9、10 弹 156 张、270 个场景、732 次执行。两个入口比对 1,000 局、94,521 个决策；1,176 个隐藏世界配对通过，八对普通融合保持一致。Small 长训所用引擎、公开死亡等预登记对照的引擎与该修订分别归档。[原生验收](raw/attack62-validation.json) · [版本包](engine/pov-v62/README.md)

在均匀采样的 392 局中，7,493 次攻击中有 2,012 次可以用同名的另一张牌合法地完成相同来源或目标的攻击，覆盖 350 局。其中 1,832 次等到了对手下一次有多个动作的决策。最近 24 个事件保留 1,658 次，最近 16 个事件加最近四次敌方攻击保留 1,767 次。此处只评价对攻击的记忆。[各字段和窗口](raw/attack-exposure-uniform.json)
沿同批真实开局交换两次同名攻击，有 38 对在交换后仅公开槽位不同。继续执行相同动作，在至多 48 个决策内，32 对到达了对手有多个合法动作、完整历史仍不同、但全部 2,988 字节和合法掩码完全相同的局面，分布在 31 局。母局均为普通七副牌，此处未测顺序上的胜率差。[可执行前缀](raw/natural-order-uniform.json)

在Small 4M 采样的 392 局中，7,899 次攻击中有 1,891 次可以用同名的另一张牌合法地完成相同来源或目标的攻击，覆盖 352 局。其中 1,750 次等到了对手下一次有多个动作的决策。最近 24 个事件保留 1,695 次，最近 16 个事件加最近四次敌方攻击保留 1,692 次。此处只评价对攻击的记忆。[各字段和窗口](raw/attack-exposure-small4m.json)
沿同批真实开局交换两次同名攻击，有 253 对在交换后仅公开槽位不同。继续执行相同动作，在至多 48 个决策内，199 对到达了对手有多个合法动作、完整历史仍不同、但全部 2,988 字节和合法掩码完全相同的局面，分布在 121 局。母局均为普通七副牌，此处未测顺序上的胜率差。[可执行前缀](raw/natural-order-small4m.json)

对 120 对仅来源顺序不同、120 对仅目标顺序不同的局面，Small 4M 的 H24 对来源可以产生数值差，对目标顺序的策略总变差和价值差最大均为 0。原因可定位至历史投影读取第 10 号字节，遗漏第 11 号字节。显式区分来源和目标的线性监督读出在留出目标顺序样本上恢复 80/80；这项标签衡量顺序的可恢复性。[冻结权重与读出](raw/history-role-readout.json)

在同一批均匀轨迹上，同时统计两次己方可选择行动之间的敌方攻击、出牌、召唤、死亡等 14 类事件。24 个普通事件位保留其总数的 94.4%；16 个普通位加四次敌方攻击及四次出牌保留 85.1%。其中攻击保留率由 93.6% 增至 97.9%，召唤由 93.4% 降至 74.9%。两种分配都使用 24 个位置。不同类型事件对策略胜率的权重仍待估计。[分类型的分母与计数](raw/history-budget-uniform.json)

在同一批Small 4M轨迹上，同时统计两次己方可选择行动之间的敌方攻击、出牌、召唤、死亡等 14 类事件。24 个普通事件位保留其总数的 93.5%；16 个普通位加四次敌方攻击及四次出牌保留 81.5%。其中攻击保留率由 98.1% 增至 98.5%，召唤由 91.2% 降至 67.2%。两种分配都使用 24 个位置。不同类型事件对策略胜率的权重仍待估计。[分类型的分母与计数](raw/history-budget-small4m.json)

### 真实牌表下的公开信念预测

复仇者的莉洁纳、米乌两副训练构筑有 8 种共同初始身份，另有 15 种各自独有。每种行为用相同己方牌组、座位、种子生成 560 对开局，每对隐藏牌表各取一副。两种行为合计 2,240 局，所有成对开局的玩家披露和原生输入均相等。下表只计每次对手完成第 1 至 4 回合后、两种牌表都出现的己方可选决策。训练和留出机会种子完全分离。对数损失用自然对数，越小越好；固定各半先验为 0.693。手牌预测只统计尚未确认的身份。[成对采样](archetype_samples.py) · [读出权重的拟合和拆分](archetype_belief.py)

| 拟合行为 → 留出行为 | 样本 | 当前公开局面 | 加最近 24 条内的出牌 | 加整局公开出牌 | 冻结 Small 全局读出 | 牌表正确率（整局） | 未知手牌损失，先验 → 公开信念 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [均匀 → 均匀](raw/archetype-belief.json) | 1,100 | 0.402 | 0.385 | 0.374 | 0.438 | 77.5% | 0.440 → 0.378 |
| [均匀 → 控场](raw/archetype-belief.json) | 1,110 | 0.229 | 0.223 | 0.220 | 0.265 | 87.2% | 0.379 → 0.317 |
| [控场 → 均匀](raw/archetype-belief.json) | 1,100 | 0.413 | 0.396 | 0.388 | 0.453 | 74.8% | 0.470 → 0.413 |
| [控场 → 控场](raw/archetype-belief.json) | 1,110 | 0.232 | 0.224 | 0.222 | 0.254 | 87.7% | 0.351 → 0.287 |

原始记录保留每个对手回合的得分、校准、共同机会种子上的损失差区间。固定开局先验、两副候选构筑、两种行为和有限训练样本限定了解释范围。该实验验证了手牌预测价值，策略收益由独立 PPO 对照检验。

### 对手带一副从未见过的构筑时

两副复仇者牌组固定相同的 17 张，在另外 23 张中改变来源。每种行为生成 336 个五路配对开局、1,680 局，涵盖 1,008 副不同的混合牌表。双方牌表只影响引擎发牌和监督标签。若混入 12/23 张异来源牌，拘泥于两副纯牌表的推断会损害手牌预测。
均匀行为下，未确认手牌的平均对数损失从各半先验的 0.450 增至 0.576。两种牌表各自独有的牌都已打出的 117 个观察时点中，模型仍有 31 次给某一纯牌表至少 90% 的概率。[逐比例复核](raw/archetype-shift.json)
控场行为下，未确认手牌的平均对数损失从各半先验的 0.373 增至 0.497。两种牌表各自独有的牌都已打出的 205 个观察时点中，模型仍有 76 次给某一纯牌表至少 90% 的概率。[逐比例复核](raw/archetype-shift.json)

保持每种行为的训练对局预算为 840，各用 1,680 局新机会评测。训练中的混合计数为 6、12、17 张；下表只计测试中从未出现过的 3、9、14、20 张四种比例。直接模型预测 15 个未确认身份的在手概率。表内对数损失越低越好，区间按配对机会种子重采样。

| 训练 → 测试行为 | 两副纯牌表推断 | 混合牌表推断 | 混合训练直接预测手牌 | 混合推断减纯牌表的 95% 区间 |
|---|---:|---:|---:|---:|
| [均匀 → 均匀](raw/hand-forecast.json) | 0.541 | 0.453 | 0.456 | [-0.099, -0.078] |
| [均匀 → 控场](raw/hand-forecast.json) | 0.513 | 0.405 | 0.413 | [-0.119, -0.097] |
| [控场 → 均匀](raw/hand-forecast.json) | 0.563 | 0.487 | 0.483 | [-0.085, -0.068] |
| [控场 → 控场](raw/hand-forecast.json) | 0.468 | 0.379 | 0.375 | [-0.098, -0.080] |

这改变了训练路线。牌表分类头适合已知比赛阵容，开放匹配应优先检验对未确认手牌组成的直接预测，并单独评测未见构筑上的策略胜率。

### 从两副牌推广到全部七副牌的未知手牌

设真实手牌多重集为 N，玩家可以保证的身份下界为 L，未知槽数为 m。监督目标是 N−L 的身份计数，预测输出为 L+m·softmax(z)。这样每次预测的期望手牌总数都等于公开手牌数，已知一张牌时仍允许暗手存在同名副本。为七副牌的 98 种初始身份各设一项，其余衍生身份按其他牌合计。估计的是各身份的条件期望数量，牌与牌之间的联合相关性尚待刻画。
均匀和控场各跑 980 场正常构筑局。同一场的双方及各回合只属于同一数据折。每种行为用 735 局拟合、245 局留出；Small 轨迹如列出，只用于外部测试。每个未知牌槽采用身份对数损失，越小越好。所有输入来自观察者可见数据。

| 拟合 → 评测 | 决策样本 | 未知牌槽 | 职业先验 | 基础状态 | 加公开区域 | 加最近出牌 | 加整局出牌 | 整局减最近的 95% 区间 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [均匀 → 均匀](raw/residual-hand-forecast-with-small.json) | 5,141 | 27,762 | 2.800 | 2.792 | 2.722 | 2.721 | 2.719 | [-0.0033, +0.0007] |
| [均匀 → 控场](raw/residual-hand-forecast-with-small.json) | 4,760 | 19,561 | 2.898 | 2.901 | 2.782 | 2.784 | 2.782 | [-0.0043, +0.0007] |
| [均匀 → Small 4M](raw/residual-hand-forecast-with-small.json) | 6,082 | 27,591 | 2.836 | 2.837 | 2.751 | 2.749 | 2.746 | [-0.0050, -0.0013] |
| [控场 → 均匀](raw/residual-hand-forecast-with-small.json) | 5,141 | 27,762 | 2.941 | 2.980 | 2.896 | 2.903 | 2.910 | [+0.0034, +0.0106] |
| [控场 → 控场](raw/residual-hand-forecast-with-small.json) | 4,760 | 19,561 | 2.762 | 2.737 | 2.612 | 2.606 | 2.606 | [-0.0033, +0.0021] |
| [控场 → Small 4M](raw/residual-hand-forecast-with-small.json) | 6,082 | 27,591 | 2.928 | 2.923 | 2.837 | 2.841 | 2.846 | [+0.0029, +0.0076] |

两种同分布评测均支持读取当前公开区域；进一步增加整局公开出牌的增益区间均跨零。在控场训练、均匀评测的行为偏移下，长历史还会恶化这个读出。特定职业的牌表推断结果与全部职业的未知牌槽指标覆盖不同的决策和标签。

### 同为零费的手牌，回合结束后要花多少费用

两份真实规则残局中，「梅格的挚友·玛丽亲」因己方 3 费随从超进化而被临时设为零费。v6.2 的 2,988 字节、合法动作及对手视角都相同。依次结束两个回合并花净 10 PP，一条路线还能打出玛丽亲，另一条已经不能。v6.3 复用己方手牌的两个保留字节，投影现有效果在当前回合结束后、仅保留永久效果时的费用。此局仅字节 [1162, 1163] 不同，对手所有观测保持一致。另用合法龙族构筑正常出牌，四局「龙骑突击」产生永久减费，四局「绚丽凤凰·小凤」让牌堆费用减半；两个入口逐步一致。前一项是隔离反例，后一项证明两种费用都能从合法牌组产生。[隔离反例](raw/cost-horizon-v63.json) · [八局实战](raw/cost-constructed-v63.json)
v6.3 通过 Rust 62 项、Python 53 项，覆盖原 156 张、270 场景、732 次执行。两个入口在 1,000 局、94,521 个决策一致，1,176 对隐藏世界通过。训练用的冻结版本维持原协议。[验收记录](raw/cost63-validation.json) · [补丁](engine/pov-v63/README.md)
七副牌均匀采样的 392 局、36,685 个决策中，0 个包含临时费用修正，0 个需要写入不同的到期费用。该反例的规则价值与原牌组中的暴露频率应分别判断。[频率](raw/cost-exposure-uniform.json)
七副牌Small 4M 采样的 392 局、36,040 个决策中，0 个包含临时费用修正，0 个需要写入不同的到期费用。该反例的规则价值与原牌组中的暴露频率应分别判断。[频率](raw/cost-exposure-small4m.json)

公开死亡记忆的早期配对实验在屏蔽组第 459 次更新后中断，已记录 940,032 个决策，最新已传回检查点为 update-0000256.pt。该次实验没有完成另一组，两组差值不可估计。后来获准使用修正后的 AMP 和同一 v6.1 引擎，从新初始化按预登记方案重做整对实验。[失败组日志](raw/swb-research-1209-163811/results/memory-masked/updates.jsonl) · [重做准入](memory_recovery_study.py)

### 修正手牌视角后重测同一搜索对手

| 被测方 | 胜／平／负 | 得分和 95% 区间 | 与旧引擎同分的对局 |
|---|---:|---:|---:|
| [board](raw/public61-arena-board.json) | 45/0/179 | 20.1% [16.5%, 23.7%] | 224/224 |
| [small-10m](raw/public61-arena-small-10m.json) | 123/4/97 | 55.8% [51.3%, 60.3%] | 224/224 |
| [small-1m](raw/public61-arena-small-1m.json) | 106/2/116 | 47.8% [43.5%, 52.0%] | 224/224 |
| [small-4m](raw/public61-arena-small-4m.json) | 123/1/100 | 55.1% [50.4%, 59.6%] | 224/224 |
| [tiny-1m](raw/public61-arena-tiny-1m.json) | 104/0/120 | 46.4% [41.5%, 50.9%] | 224/224 |
| [tiny-4m](raw/public61-arena-tiny-4m.json) | 101/4/119 | 46.0% [42.0%, 50.2%] | 224/224 |
相对同模型的 1M 检查点，small-10m 在同一批开局的搜索对手得分变化 +8.0 个百分点，按牌组分层、机会种子聚类的 95% 区间为 [+2.0, +13.8]。此区间只覆盖评测种子。[逐场记录](raw/public61-arena-small-10m.json)
相对同模型的 1M 检查点，small-4m 在同一批开局的搜索对手得分变化 +7.4 个百分点，按牌组分层、机会种子聚类的 95% 区间为 [+1.8, +13.2]。此区间只覆盖评测种子。[逐场记录](raw/public61-arena-small-4m.json)
相对同模型的 1M 检查点，tiny-4m 在同一批开局的搜索对手得分变化 -0.4 个百分点，按牌组分层、机会种子聚类的 95% 区间为 [-6.0, +5.4]。此区间只覆盖评测种子。[逐场记录](raw/public61-arena-tiny-4m.json)

## 7. Colab 实际费用

起始余额 199.935625 CU，最新账户读数 186.477863 CU，余额差 13.457762 CU。读数时有 0 个活动实例，合计费率 0.00 CU/小时。核对时间 2026-12-10T00:29:09.241655+00:00。账户实扣包含准备、失败尝试和传输，逐项见 CU_LEDGER.json 与各次分配目录中的计量记录。


| 分配与收据 | 实验 | 账户实测 CU/h | 释放时余额差 CU |
|---|---|---:|---:|
| [swb-research-1209-124425](raw/swb-research-1209-124425/contract.json) | pilot | 1.32 | 0.000000 |
| [swb-research-1209-124559](raw/swb-research-1209-124559/contract.json) | pilot | 1.32 | 0.391525 |
| [swb-research-1209-131759](raw/swb-research-1209-131759/contract.json) | resume_pilot | 1.32 | 1.318413 |
| [swb-research-1209-142453](raw/swb-research-1209-142453/contract.json) | precision | 1.32 | 0.308184 |
| [swb-research-1209-143502](raw/swb-research-1209-143502/contract.json) | obsstudy | 1.32 | 0.851950 |
| [swb-research-1209-151715](raw/swb-research-1209-151715/contract.json) | memory_study | 未单独采到 | 0.000000 |
| [swb-research-1209-151913](raw/swb-research-1209-151913/contract.json) | scale_small | 1.32 | 1.677882 |
| [swb-research-1209-163811](raw/swb-research-1209-163811/contract.json) | memory_study | 1.32 | 0.654837 |
| [swb-research-1209-170728](raw/swb-research-1209-170728/contract.json) | scale_small_resume | 1.32 | 1.678375 |
| [swb-research-1209-183247](raw/swb-research-1209-183247/contract.json) | memory_study | 1.32 | 0.000000 |
| [swb-research-1209-183730](raw/swb-research-1209-183730/contract.json) | memory_study | 1.32 | 1.102463 |
| [swb-research-1209-194509](raw/swb-research-1209-194509/contract.json) | board_study | 1.32 | 1.644495 |
| [swb-research-1209-210120](raw/swb-research-1209-210120/contract.json) | leader_study | 1.32 | 2.056661 |
| [swb-research-1209-224030](raw/swb-research-1209-224030/contract.json) | belief_study | 1.32 | 0.868034 |
| [swb-research-1209-232350](raw/swb-research-1209-232350/contract.json) | seed_replication | 1.32 | 0.794641 |


按可恢复训练经验分摊账户实扣。这里计入分配期间的准备、失败或重算、导出及评估，和短测表里的稳态估算分别列示。

| 账期范围 | 账户实扣 CU | 新增可恢复训练决策 | 实扣 CU/百万 |
|---|---:|---:|---:|
| [resume_pilot](raw/swb-research-1209-131759/released.json)，首次基线至恢复完成，含早期失败、性能基准、重算、传输和评估 | 1.7099 | 1,048,576 | 1.631 |
| [obsstudy](raw/swb-research-1209-143502/released.json)，单次分配期间的账户差额，含其准备、基准、训练、传输和评估 | 0.8519 | 2,097,152 | 0.406 |
| [scale_small](raw/swb-research-1209-151913/released.json)，单次分配期间的账户差额，含其准备、基准、训练、传输和评估 | 1.6779 | 4,456,448 | 0.377 |
| [memory_study](raw/swb-research-1209-163811/released.json)，单次分配期间的账户差额，含其准备、基准、训练、传输和评估 | 0.6548 | 524,288 | 1.249 |
| [scale_small_resume](raw/swb-research-1209-170728/released.json)，单次分配期间的账户差额，含其准备、基准、训练、传输和评估 | 1.6784 | 4,497,408 | 0.373 |
| [memory_study](raw/swb-research-1209-183730/released.json)，单次分配期间的账户差额，含其准备、基准、训练、传输和评估 | 1.1025 | 2,097,152 | 0.526 |
| [board_study](raw/swb-research-1209-194509/released.json)，单次分配期间的账户差额，含其准备、基准、训练、传输和评估 | 1.6445 | 4,194,304 | 0.392 |
| [leader_study](raw/swb-research-1209-210120/released.json)，单次分配期间的账户差额，含其准备、基准、训练、传输和评估 | 2.0567 | 4,194,304 | 0.490 |
| [belief_study](raw/swb-research-1209-224030/released.json)，单次分配期间的账户差额，含其准备、基准、训练、传输和评估 | 0.8680 | 2,097,152 | 0.414 |

## 8. 当前瓶颈

T4 Small 的 128 环境测试中，PPO 更新占计时墙钟 83.4%，环境步进占 1.0%。推理、采样、传输及同步在正常训练中合并计时。独立分段测量使用强制同步，不能直接替代正常吞吐。

同为 128 环境和 128 minibatch，T4 Small 的原生 FP16 为 908.9 决策/秒，是软件支持 BF16 的 2.88 倍。512 环境、512 minibatch 录得 1188.1；环境数增至 1,024 后为 1165.5。这四组均为短测，优化步频和学习结果另计。

独立逐段同步测量中，每批上传观测与掩码 0.242 ms，模型前向 19.616 ms，掩码采样 0.471 ms，传回动作 0.051 ms，CPU 环境 2.228 ms。各段强制同步，用来定位开销。[设备事件与主机计时](raw/swb-research-1209-142453/results/fenced-timing.json)

资源读数是每秒采样的中位数。CPU 为进程占用，100% 约相当于一个逻辑核心；显存列为张量分配峰值。

| 运行 | GPU 利用率 | CPU 进程利用率 | 峰值显存 GiB | 推理、采样与同步占比 | PPO 更新占比 |
|---|---:|---:|---:|---:|---:|
| [base-128](raw/swb-research-1209-124559/results/base-128/summary.json) | 98% | 100% | 2.03 | 14.7% | 84.1% |
| [small-128](raw/swb-research-1209-124559/results/small-128/summary.json) | 95% | 99% | 0.97 | 14.6% | 83.4% |
| [base-fp16-128](raw/swb-research-1209-142453/results/base-fp16-128/summary.json) | 92% | 100% | 1.73 | 13.7% | 84.1% |
| [small-fp16-128](raw/swb-research-1209-142453/results/small-fp16-128/summary.json) | 76% | 100% | 0.83 | 15.0% | 81.4% |
| [small-fp16-128-fused](raw/swb-research-1209-142453/results/small-fp16-128-fused/summary.json) | 80% | 100% | 0.83 | 15.1% | 81.8% |
| [tiny-1m-local](raw/tiny-1m-local/summary.json) | 24% | 98% | 0.16 | 52.9% | 45.0% |

## 9. 后续优先级

把公开规则状态、未知手牌的信念以及会改变结算的场上顺序分别纳入训练合同。比较等经验量的冻结对手得分、战术和职业外推，再按实际 CU 选择规模。下一阶段的操作和通过条件见 [NEXT_STEPS.md](NEXT_STEPS.md)。

### 用已测 T4 规划后续规模

以恢复阶段 985.6 个完整 PPO 环境决策/秒和该分配实扣 0.373 CU/百万新增决策估算。实测 4,481,024 个环境决策里，当前学习策略有多个合法动作可选的环节占 75.9%；折算每百万此类学习机会约 0.492 CU。这里只外推同一硬件与训练配置的时间、费用和机会数。[稳态更新明细](raw/swb-research-1209-170728/results/scale-learn/summary.json) · [分配实际账单](raw/swb-research-1209-170728/released.json)

| 后续安排 | 新增环境决策 | 预计单 T4 训练时数 | 按实扣折算的 CU |
|---|---:|---:|---:|
| 三个独立训练种子，各 10M | 30,000,000 | 8.5 | 11.2 |
| 由 10,002,432 接着训练至 100M | 89,997,568 | 25.4 | 33.6 |
| 由 10,002,432 接着训练至 1B | 989,997,568 | 279.0 | 369.5 |

这些是排期估计；新的规则、观测、显式历史长度、对手池和评估频率都可能改变实际成本。恢复阶段仅覆盖一段 T4 工作负载。未来研究应先比较独立训练种子与留出对手上的能力增量，再决定是否继续增加决策数。

## 10. 仍未解决的问题

当前模型历史有截断，第一层的事件种类和官方展示约定仍有覆盖边界。泛化证据限于训练的七副牌、一副留出主教、有限训练种子和固定对手。240 个补充残局共享 12 个模板，反例也依赖特定互动。Apple Silicon 已在 Windows 交叉生成含 PyO3/NumPy 的 ARM64 Rust 库并核查 258 个 Mach-O 可重定位目标。最终扩展链接、原生导入、MPS 算子和 M5 Max 端到端吞吐仍需真机。[交叉编译收据](raw/apple-arm64-object.json)

旧 Python 工程完整套件首轮结果为 Ran 2901 tests in 1786.335s，FAILED (failures=10, errors=9, skipped=4)。依赖重测结果为 Ran 2938 tests in 1795.508s，FAILED (failures=11, errors=7, skipped=4)。原始错误在 raw/legacy-unittest*.log。该套件与原生引擎验收单独统计。


收尾时重跑根项目：Ran 2938 tests in 2087.598s；FAILED (failures=11, errors=7, skipped=2)。与前次含可选依赖的重跑比较，18 个未通过项的身份相同。根项目编译、1,000 局随机对战和混合对战完成。研究目录的完整测试另计为 Ran 63 tests in 21.055s，OK。[根项目](raw/root-closeout-unittest.log) · [研究目录](raw/research-closeout-suite.log) · [随机对战](raw/root-closeout-selfplay1000.log) · [混合对战](raw/root-closeout-mixed-match.log)

在隔离目录用 Git 记录的原始 LF 文件、同一提交历史和独立临时索引重跑上述 18 项，17 项仍红，另 1 项因为缺少模拟器素材而跳过。历史报告的规则摘要与其自身提交的 119 份规则文件在 LF、CRLF 两种写法下都不匹配。此次复核也确认缺少冻结的 500k 二进制权重。原报告与历史权重均保留原样。[隔离复核](raw/legacy-frozen-diagnosis.json) · [三个提交的规则字节](raw/legacy-rulehash-provenance.json)