"""Interpret matched rollout, small readout and fresh-initialization trials from archived records."""
import json


def collect(raw):
    def read(p):return json.loads(p.read_bytes())
    data={}
    for tag in ("chance8-contract","pov8-native-throughput","replicated-arenas","tactical-residual-fit",
                "hidden-lethals-qualification","tactical-residual-evaluation","fusion-training-divergence"):
        f=raw/(tag+".json")
        if f.is_file():
            d=read(f);data[tag]={k:v for k,v in d.items() if k not in ("cases","blocks","curve")}
            if tag=="tactical-residual-fit":data[tag]["initial_objective"]=d["curve"][0];data[tag]["chosen_objective"]=d["curve"][d["chosen_epoch"]]
    data["chance"]={}
    for kind in ("witness","1m","4m","10m"):
        f=raw/f"chance8-{kind}.json"
        if f.exists():data["chance"][kind]=read(f)["summary"]["all"]
    data["teacher"]={}
    for split in ("train","development","heldout"):
        f=raw/f"tactical-teacher-{split}.json"
        if f.exists():data["teacher"][split]=read(f)["stats"]
    x,y=raw/"tactical-baseline-vs-board.json",raw/"tactical-residual-vs-board.json"
    if x.exists() and y.exists():
        from paired_progress import score_changes
        data["tactical_arena"]=score_changes(read(x),read(y))
    data["factorial"]={}
    for seed in (191,307):
        f=raw/f"fusion-factorial-{seed}.json"
        if f.exists():
            z=read(f);data["factorial"][seed]={k:z[k] for k in ("training_seed","totals","effects","archived_raw_same")}
    data["replications"]={}
    from late_decision_evidence import collect as late_decisions
    data["late_decisions"]=late_decisions(raw)
    for f in raw.glob("swb-research-*/results/replica-*-vs-init.json"):
        z=read(f);data["replications"][f.stem]=dict(score=z["score"],ci=z["paired_95_interval"],games=z["games"],source="raw/"+f.relative_to(raw).as_posix())
    data["replication_board"]={f.stem:read(f) for f in sorted(raw.glob("seed-replica-*-board-change.json"))}
    if (raw/"replica-strength.json").exists():data["replica_strength"]=read(raw/"replica-strength.json")
    if (raw/"replica-deployment.json").exists():data["replica_deployment"]=read(raw/"replica-deployment.json")
    return data


def paragraphs(d):
    out=[]
    if "pov8-native-throughput" in d:
        v=d["pov8-native-throughput"];rates=v["rates_native_decisions_s"];pair=v["relative_native_time"]["v8_binary_v8_input_over_v7_binary_v7_input"]
        out+=["","### 场上历史提取的时间成本","",
            f"本机四个原生工作线程、196 个环境与 128 步，12 个配对区块把三种执行顺序完整轮换两遍。v7 原生步骤为 {rates['v7_binary_v7_input']:,.0f} 决策/秒，v8 编码 3,172 字节为 {rates['v8_binary_v8_input']:,.0f}。新旧步骤耗时的区块中位比为 {pair['median_time_ratio']:.3f}，区间 {pair['paired_block_median_95'][0]:.3f}–{pair['paired_block_median_95'][1]:.3f}。每区块两种代码的全部 v7 前缀、动作、掩码和终局均相同。测试时有并行本地训练，数字只覆盖原生 step 和输出缓冲区写入；实际 PPO 速度采用前述独立训练记录。[逐区块计时和哈希](raw/pov8-native-throughput.json)"]
    if "hidden-lethals-qualification" in d:
        q=d["hidden-lethals-qualification"]["runs"].values()
        out+=["",f"对保留的 {sum(r['variants'] for r in q):,} 个隐藏世界做了额外独立核查。双方适配器逐步执行至根，同时对行动者核对 {sum(r['paired_prefix_boundaries'] for r in q):,} 个边界和 {sum(r['matched_own_command_descriptions'] for r in q):,} 条自己实际选择过的完整命令描述。[逐行为和干预类核查](raw/hidden-lethals-qualification.json)"]
    if d["chance"]:
        out+=["","### 单独更换尚未发生的随机结算","",
            "离线克隆保留双方手牌、完整牌序、所有公开与私人历史，仅换掉尚未执行的效果随机流。正对照中巴别隆城第一段随机伤害在 256 个新种子下分别命中两个槽位 124、132 次；同一新种子逐次重放得到相同内部状态。对 246 个普通构筑的混合斩杀根，如果一条路径完全没有消耗引擎随机数，保留原结果；其余根各取 128 条未来随机流。固定见证照原命令，模型每一步重新读取当时可见的信息。[克隆隔离与重复性](raw/chance8-contract.json)","",
            "| 行动者 | 原种子成功 | 经过效果 RNG 的根 | 新随机流下成败均出现的根 | 平均成功率 |","|---|---:|---:|---:|---:|"]
        for name,z in d["chance"].items():
            out.append(f"| [{name}](raw/chance8-{name}.json) | {z['nominal_wins']}/{z['roots']} | {z['touched_future_rng']} | {z['heterogeneous_roots']} | {z['success']:.2%} |")
        out.append("同一张仍未抽取的牌，其位置在这项试验中固定。上节重排余牌的结果须单独解释。")
    if "replicated-arenas" in d:
        out+=["","### 相同对局种子下的两次训练","",
            "每个训练种子各有 224 对机会、448 局换边。计算均值的区间时，每次在同一牌组配对中重抽机会种子，同时保留两个训练种子及其两次换边。区间只反映固定这两对权重后的对局抽样不确定性。","",
            "| 对照 | 两个训练种子的处理组得分 | 固定两组权重的均值及 95% 区间 |","|---|---:|---:|"]
        for name,z in d["replicated-arenas"]["studies"].items():
            vals="、".join(f"{s['score']:.1%}" for s in z["per_seed"]);lo,hi=z["conditional_95"];label={"board_order":"场上位置","fusion":"训练时过滤已取消融合"}[name]
            out.append(f"| [{label}](raw/replicated-arenas.json) | {vals} | {z['score']:.1%}（{lo:.1%}–{hi:.1%}） |")
    if d["teacher"]:
        out+=["","### 普通对局实测的战术监督","",
            "按公开条件，从敌方血量不超过 10 的主阶段取每局至多两个决策。每个合法首着分别搜索最多 320 次原生转换并保留未决标志。已找到无需未来随机数、没有指定摸牌等事件的赢路才用于正监督；这项筛选仍未覆盖所有隐藏条件。其余局面约束模型接近原策略。实验只拟合最后候选激活上的 256 个系数，主干和价值头冻结。此方法采用一次搜索示范及行为拟合；完整 Expert Iteration 还会将改进策略回馈搜索。[原方法](https://proceedings.neurips.cc/paper/2017/hash/d8e1344e27a5b08cdfd5d027d9b8d6de-Abstract.html) · [预登记](raw/tactical-distillation-design.json)","",
            "| 分割 | 普通开局 | 抽取的决策 | 示范可赢 | 通过筛选 | 已穷尽无解 | 上限内未决 |","|---|---:|---:|---:|---:|---:|---:|"]
        for split,z in d["teacher"].items():
            out.append(f"| [{split}](raw/tactical-teacher-{split}.json) | {z['normal_resets']} | {z['roots']} | {z['roots_with_witness']} | {z['roots_with_stable_witness']} | {z['exhaustive_negatives']} | {z['unknown_without_witness']} |")
    if "tactical-residual-fit" in d:
        z=d["tactical-residual-fit"];out.append(f"以独立开发集选择第 {z['chosen_epoch']} 轮，开发目标由 {z['initial_objective']['development']:.4f} 到 {z['chosen_objective']['development']:.4f}。冻结主干共学习 {z['parameters']} 个附加系数，权重重新加载后前向结果逐位一致。[模型和选轮数记录](raw/tactical-residual-fit.json)")
    if "tactical-residual-evaluation" in d:
        out+=["","两个策略分别在同一局面实际行动至交回合或最多八次命令。区间在牌组内按原正常对局的机会种子聚类，保留同一对局中的多个局面。","",
            "| 范围 | 父模型完成 | 加读出完成 | 配对变化及 95% 区间 |","|---|---:|---:|---:|"]
        for key,r in d["tactical-residual-evaluation"]["summary"].items():
            lo,hi=r["paired_game_95"];out.append(f"| [{key}](raw/tactical-residual-evaluation.json) | {r['parent_wins']}/{r['roots']} | {r['overlay_wins']}/{r['roots']} | {100*r['delta']:+.2f} 个百分点（{100*lo:+.2f} 至 {100*hi:+.2f}） |")
    if "tactical_arena" in d:
        z=d["tactical_arena"];lo,hi=z["paired_95"];out.append(f"不按血量或战术筛选的完整对局，对同一个固定控场对手分别完成 {z['games']} 局，父模型 {z['score_parent']:.1%}、新读出 {z['score_later']:.1%}，变化 {100*z['delta']:+.2f} 个百分点（95% 区间 {100*lo:+.2f} 至 {100*hi:+.2f}）。[父模型](raw/tactical-baseline-vs-board.json) · [训练后的读出](raw/tactical-residual-vs-board.json)")
    if d["factorial"]:
        out+=["","对融合训练对照再做部署诊断。每个训练种子、每个条件各 224 局，对同一组权重分别启用谁的重复菜单过滤。所有分数从经过过滤训练的一方看。","",
            "| 训练种子 | 两方均关闭 | 仅该方开启 | 仅控制方开启 | 两方均开启 |","|---|---:|---:|---:|---:|"]
        for seed,z in d["factorial"].items():
            out.append(f"| [{seed}](raw/fusion-factorial-{seed}.json) | "+" | ".join(f"{r['score']:.1%}" for r in z["totals"])+" |")
    if d["replications"]:
        out+=["","### 全新初始化的首个百万决策",""]
        for name,z in sorted(d["replications"].items()):
            out.append(f"独立 {name} 在修正后的 r65 从随机初始化起训练 1,048,576 决策，对自身的冻结初始策略得分 {z['score']:.1%}（{z['games']} 局，95% 区间 {z['ci'][0]:.1%}–{z['ci'][1]:.1%}）。[原始对局]({z['source']})")
        for name,z in d["replication_board"].items():
            lo,hi=z["paired_95"]
            out+=["",f"种子 {z['training_seed']} 用独立的 224 个完整对局面对相同固定控场。初始得分 {z['score_parent']:.2%}，训练后 {z['score_later']:.2%}，同一开局的配对变化为 {100*z['delta']:+.2f} 个百分点（{100*lo:+.2f} 至 {100*hi:+.2f}）。[逐座位与开局](raw/{name}.json)"]
    if "replica_strength" in d:
        q=d["replica_strength"]
        out+=["","为测量接近实战的相对强度，两份学习策略分别对同一份历史 Small 1M，用修订后的 v9、独立开局和相同座位分配再打一次，也安排两份策略直接对战。每个协议 224 局。这里的估计区间只覆盖开局抽样。[冻结对手与预先记录的赛程](raw/replica-strength-design.json)","",
              "| 对战 | 左方得分 | 配对 95% 区间 |","|---|---:|---:|"]
        for k,label in (("647","647 对历史 1M"),("983","983 对历史 1M"),("647-vs-983","647 对 983")):
            if k in q["rows"]:
                r=q["rows"][k];lo,hi=r["ci"]
                out.append(f"| [{label}](raw/{r['source']}) | {r['score']:.2%} | {lo:.2%}–{hi:.2%} |")
        if "same_reference_983_minus_647" in q:
            dlt=q["same_reference_983_minus_647"];lo,hi=dlt["paired_95"]
            out+=["",f"面对同一历史对手，同开局下 983 相对 647 的得分差为 {100*dlt['delta']:+.2f} 个百分点（{100*lo:+.2f} 至 {100*hi:+.2f}）。两次独立初始化可揭示这两条轨迹之间的差异；10M 多训练种子的结果仍需要另测。[逐机会配对](raw/replica-strength.json)"]
    if "fusion-training-divergence" in d:
        for seed,z in d["fusion-training-divergence"]["seeds"].items():
            c,g=z["control"],z["guarded"]
            out+=["",f"训练种子 {seed} 的两臂在前 {z['identical_logged_prefix_updates']} 次更新中，已记录的优化与环境指标逐项相同。第一次有资格过滤是在控制组第 {c['first_eligible_update']} 次更新；最终控制组重复选回已取消的融合 {c['counts'].get('confirmed_begin_reselected',0):,} 次，过滤训练组 {g['counts'].get('confirmed_begin_reselected',0):,} 次。减少重复后自博弈采到的对局和参数轨迹随之变化。[按更新对齐的原始诊断](raw/fusion-training-divergence.json)"]
    if "replica_deployment" in d:
        out+=["","相同冻结模型在本地 CUDA FP32 做了独立部署复验。两边均按分数取合法动作，双方座位和随机种子保持一致。CPU 使用缓存及 56 局批次，GPU 采用 224 局批次，耗时包含各自的实际评测循环。[先行记录的协议](raw/replica-deployment-design.json) · [配对归档](raw/replica-deployment.json)","",
              "| 左方／右方 | GPU 得分 | GPU 用时（秒） | 与 CPU 终局得分不同的局数 |","|---|---:|---:|---:|"]
        for tag,label in (("647-vs-983","647／983"),("983","983／历史 1M"),("647","647／历史 1M")):
            r=d["replica_deployment"]["rows"].get(tag)
            if r:
                delta=r.get("gpu_minus_cpu")
                compared=str(delta["improved"]+delta["declined"])+" / 224" if delta else "尚无对应 CPU 完整表"
                out.append(f"| [{label}](raw/{r['source']}) | {r['score']:.2%} | {r['seconds']:.1f} | {compared} |")
    from late_decision_evidence import section as late_section
    out.extend(late_section(d["late_decisions"]))
    return out
