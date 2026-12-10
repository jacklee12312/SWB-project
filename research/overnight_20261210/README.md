# SWB 强化学习研究快照

本次引擎验收对应 `swb-core` 的 `bd9d80f166c0f76f17e8ae0b7907a1f868f99290`。两个仓库都使用 `codex/overnight-20261210` 分支。要恢复同一源码，也可以在 `02597ae86072df062090af6c24d1d3cdf8c92c11` 上应用累积补丁。[引擎补丁](engine/pov-v91/core.patch) · [引擎文件哈希](engine/pov-v91/manifest.json)

- [最终报告](FINAL_REPORT.md) 汇总了观测修复、模型学习效果和训练成本。
- [玩家观测规格](OBSERVATION_SPEC.md) 和[模型架构](ARCHITECTURE.md)说明了玩家可知信息、训练投影及候选动作如何对应。
- [实验记录](EXPERIMENTS.md)、[性能数据](BENCHMARKS.json)和[CU 账本](CU_LEDGER.json)可追溯到逐对局结果、训练计时及实例释放回执。

Git 保存了研究代码、各阶段引擎补丁、图表和实验记录。完整的 PyTorch 检查点、NumPy 数据包与已编译运行时保存在原研究工作区。主线 10M 检查点的文件名、字节数和 SHA-256，以及迁移后检查点的路径与哈希，都记录在[最终验收回执](raw/deliverable-verification.json)。报告中指向这些本地大文件的链接在原工作区可用。
