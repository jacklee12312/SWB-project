# v6.1 敌方手牌的公开下界

本目录的 core.patch 基于 02597ae86072df062090af6c24d1d3cdf8c92c11。manifest.json 记录逐文件哈希。Game 与 BatchEnv 共用基于公开行动更新的多重集。普通融合隐藏素材，创造物融合按既有公开约定处理。同名卡的公开打出、秘密移入牌堆、全手重抽均不再查询私密实例的可见标签以确定对手知识。

[验收收据](../../raw/hand61-validation.json) · [八对构筑开局](../../raw/fusion-constructed-v61.json) · [补丁核验](../../raw/patch-verification.json)
