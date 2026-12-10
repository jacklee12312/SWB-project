# 公开死亡记录的观测扩展

这份补丁从 manifest.json 列出的 Rust 基线完整检出即可应用，包含 v4b 的视角修复。普通 Game.observation_v4() 和批量 observation_version=4 仍返回 2,816 字节。Game.observation_v5() 和批量 observation_version=5 返回 2,956 字节。

后缀的第一组 70 字节属于观察者，第二组属于对手。每组头部 6 字节依次为从开局记录（u8）、计数饱和或无法编码身份（u8）、身份未知的死亡次数（u16）、超出槽位的身份数（u16）。其后是最多 16 个按公开卡牌 ID 排序的「卡牌索引、死亡次数」配对（各 u16，小端）。完整的已知多重集可在 player_information 的 public_deaths 读取。导入局面的前缀未知，开启记录后只累计新披露的事件。

原生验收在 tests/test_public_deaths.py 和 tests/public_death_encoding.rs。对应策略能用 train.py --rule-memory visible 训练，等参数对照使用 --rule-memory masked。冻结的 v4a/v4b 实验保留各自版本。
