# v6.2 攻击声明时的公开槽位

本目录含从基准 02597ae86072df062090af6c24d1d3cdf8c92c11 起的完整补丁，包含 v6.1 手牌修订。每个攻击历史记录新增来源与目标当时所在的场上位置，原生打包复用既有两个保留字节。两次同名卡攻击只在来源顺序不同时也可区分。场上单位在结算中离场时仍能恢复原声明位置。

[同名来源的反例](../../identical_attacker_signal.py) · [定向测试](../../raw/v62-runtime/tests/test_attack_history_slots.py) · [补丁验证](../../raw/patch-verification.json)
