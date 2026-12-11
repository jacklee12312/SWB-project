# SWB 回合内搜索训练实验

[结果报告](REPORT.md) 给出配对对局、额度和实验结论。[实验方案](PROTOCOL.md) 记录原始对照，[后续实验](SEARCH_FOLLOWUP.md) 记录冻结模型实战表现出现后增加的比较。[独立账本](CU_LEDGER.json) 记录 Colab 申请和释放，[模型索引](MODELS.json) 给出已完整回传的部署权重与 SHA-256。所有权重留在本机 raw 目录。

## 训练与评测入口

在研究目录运行。需要已安装的 PyTorch、NumPy、psutil 和已通过验收的 swb-core Python 绑定。此工作区已有 2026-12-10 的冻结运行时和依赖，在 PowerShell 7 中可按下列方式选择。

```powershell
$lab = (Get-Location).Path
$previous = (Resolve-Path ../overnight_20261210).Path
$env:SWB_CORE_ROOT = Join-Path $previous 'raw/pov91-runtime'
$env:PYTHONPATH = "$env:TEMP/swb-torch-cu121-py312;$env:TEMP/swb-overnight-py312-deps;$previous;$lab"
py -3.12 -B -m unittest test_experiment -v
```

`prepare.py` 从已归档的 10M 检查点提取模型，并逐张量核对。原实验使用同一初值、每种子 12 次完整采样与更新、每次 49 个完整或引擎截断的对局、2 轮 PPO、每轮 18 个小批次。下列命令可在新的输出目录复现单个种子。

```powershell
py -3.12 -B experiment.py train --mode action --parent raw/parent.pt --out raw/replay-action --seed 701 --games 49 --updates 12 --epochs 2 --minibatches 18 --save-every 4
py -3.12 -B experiment.py train --mode turn --parent raw/parent.pt --out raw/replay-turn --seed 701 --games 49 --updates 12 --epochs 2 --minibatches 18 --save-every 4
py -3.12 -B experiment.py eval --mode turn --rival-mode action --parent raw/replay-turn/weights-0012.pt --rival raw/replay-action/weights-0012.pt --seed 800701000 --games 98 --batch 32 --out raw/replay-arena
```

`--games 98` 在评测中表示 98 个独立开局，每个开局换边两局。`--mode turn_clock` 是逐动作采样、整回合 PPO。`no_forced_end` 在搜索预算用尽时继续规划。`guided` 额外需要 `--guide raw/parent.pt --end-value raw/end-critic-stream/value.npz`。部署模式和权重可以分别指定。训练时传入 `--restart-every N` 可在完整对局批次边界保存优化器、随机数状态、开局游标和部署权重校验值。用 `--resume-state` 指定该文件并使用新输出目录。最初付费阶段保存了部署权重，后续阶段增存优化器续训文件。

## 文件与口径

- `experiment.py` 实现真实游戏采样、候选计划的分类分布、带视角符号的 GAE 和整回合联合 PPO 概率比。
- `turn_search.py` 在玩家视角的公开重建上枚举或剪枝。`guided.py` 使用冻结策略预测后续动作。`end_value.py` 训练公开回合末价值，`stream_endstates.py` 只在自然对局实际选择结束回合时取样。
- `exact_audit.py` 给出搜索分支数量与在有限假想世界中可穷尽的范围。`cycle_witness.py` 检查真实对局中的可重复菜单操作。`tactical_eval.py` 独立重算既有战术题的致胜动作，再检验完整执行。
- `owner.py` 和 `overnight.py` 使用已授权的 Colab CLI，按北京时间截止时间、账户余额与实测费率管理实例。`meter.py` 单独读取账户。已回传的逐局胜负、开局摘要、轨迹摘要、训练开销及权重位于 `raw/swb-research-*/results`。
- `summarize.py`、`report.py` 和 `model_index.py` 从原始材料生成汇总。跨 GPU、PyTorch 版本及批形状的浮点采样结果可能有差异，以已归档实测与权重哈希为准。

## 追加对照的复核

| 研究问题 | 可执行入口或材料 |
|---|---|
| 在同一发牌、同一座位，换搜索或换训练权重会怎样 | [配对得分及胜负变化](PAIRED_EFFECTS.json)，[训练开局核对](OPENINGS.json) |
| 同一模型提高穷举预算是否有益 | `experiment.py eval --mode exact --end-value raw/end-critic-stream/value.npz --eval-exact-nodes 800`，其余参数沿用上面的评测示例，选择对应的权重 |
| 从概率分布出牌、或只用最终胜负训练 | 评测加 `--sample-eval`，训练加 `--gamma 1 --gae-lambda 1` |
| 只在模拟找到斩杀时采用搜索 | `--mode certificate`，[独立 CPU 对照](raw/independent-tactical/summary.json) |
| 哪些真实对局因战术搜索由负转胜 | [逐动作复现的四个开局](raw/natural-tactical-examples.json) |
| 每个最终检查点能解多少道斩杀题 | [最终模型及实际部署策略的战术成绩](raw/final-tactical-index.json) |
| 固定同一局面，只改变本回合决策 | [逐局面命令及续局得分](raw/state-turn-intervention.json)，由 `state_turn_intervention.py` 生成 |
| 打开着的目标菜单是否妨碍搜索 | [公开动作前缀诊断](raw/pending-target-diagnosis.json) |
| 训练中到达命令上限的对局 | [首轮真实命令轨迹复核](raw/capped-replay-diagnosis.json) |
| 对称限制反复取消融合后重新训练 | 训练与评测均加 `--limit-fusion-retries`，[选择出的截断局续局对照](raw/cancel-intervention.json) |
| 权重和配对记录能否完整复读 | `audit_delivery.py`，[逐文件核验汇总](raw/delivery-audit.json) |

