"""Report independently measured tactical families, recovery, and rules-memory results."""
from pathlib import Path
import json
import re

def read(path):
    return json.loads(path.read_bytes())

def collect(lab):
    raw=lab/"raw"
    data={}
    for filename in ["reanimation-memory","resume-equality","colab-resume-parity","study-ready","deck-bounds-196","model-sizes","historical-provenance","v4b-1000-games"]:
        path=raw/(filename+".json")
        if path.is_file():data[filename]=dict(source=path.relative_to(lab).as_posix(),evidence=read(path))
    stress=[]
    for path in sorted(raw.glob("stress-*.json")):
        obj=read(path)
        stress.append(dict(source=path.relative_to(lab).as_posix(),**{k:v for k,v in obj.items() if k!="cases"}))
    for filename in ["reanimation-full-input-pair","reanimation-memory-pair","death-encoding-overhead","hidden-world-interventions-v5","v5-1000-games","rule-probe-results","rule-probe-results-paired","rule-decoder-holdout","value-collision","checkpoint-tournament"]:
        path=raw/(filename+".json")
        if path.is_file():data[filename]=dict(source=path.relative_to(lab).as_posix(),evidence=read(path))
    data["on_policy_memory"]=[dict(source=p.relative_to(lab).as_posix(),**{k:v for k,v in read(p).items() if k!="per_game"}) for p in sorted(raw.glob("reanimation-visit-*.json"))]
    data["tactical_stress"]=stress
    for name in ("small-scale-recovery","public-search-contract"):
        p=raw/(name+".json")
        if p.is_file():data[name]=dict(source=p.relative_to(lab).as_posix(),evidence=read(p))
    data["public_search_arenas"]=[dict(source=p.relative_to(lab).as_posix(),**{k:v for k,v in read(p).items() if k!="cases"})
        for p in sorted(raw.glob("public-arena-*.json"))]
    recovery=[]
    for session in raw.glob("swb-research-*/contract.json"):
        if read(session).get("mode")!="scale_small_resume":continue
        log=session.parent/"results/scale-learn/updates.jsonl"
        if log.exists():
            rows=[json.loads(line) for line in log.read_text().splitlines() if line.strip().endswith("}")]
            if rows:
                recovery.append(dict(source=log.relative_to(lab).as_posix(),updates=len(rows),last_update=rows[-1]["update"],
                                     verified_optimizer_steps=sum(r["optimizer_steps"] for r in rows),
                                     scaler_backoffs=sum(r.get("amp_backoffs",0) for r in rows),last_scale=rows[-1].get("amp_scale")))
    data["paid_scale_recovery"]=recovery
    natural=raw/"natural-attack-opportunities.json"
    if natural.exists():
        bank=read(natural)
        data["natural_bank"]={k:v for k,v in bank.items() if k!="cases"}|{"source":natural.relative_to(lab).as_posix()}
        chances=[]
        for p in sorted(raw.glob("natural-*.json")):
            if p==natural:
                continue
            item=read(p)
            if isinstance(item,dict) and "checkpoint_sha" in item:
                chances.append({k:v for k,v in item.items() if k!="cases"}|{"file":p.relative_to(lab).as_posix()})
        data["natural_policies"]=chances
    data["cross_process"]=[dict(source=p.relative_to(lab).as_posix(),**read(p)) for p in sorted(raw.glob("cross-process-*.json"))]
    data["cuda_replay"]=[dict(source=p.relative_to(lab).as_posix(),evidence=read(p)) for p in raw.glob("swb-research-*/results/cuda-replay.json")]
    for name in ("zoe-protection-constructed","zoe-v6-constructed","v6-validation","v6-1000-games","hidden-world-interventions-v6","opening-info-50k","opening-belief-20k","deck-joint-4k"):
        path=raw/(name+".json")
        if path.is_file():
            data[name]=dict(source=path.relative_to(lab).as_posix(),evidence=read(path))
    for name in ("board-order-pairs","board-order-frozen","board-order-readout"):
        p=raw/(name+".json")
        if p.exists():
            data[name]=dict(source=p.relative_to(lab).as_posix(),evidence={k:v for k,v in read(p).items() if k!="cases"})
    data["leader_visits"]=[dict(source=p.relative_to(lab).as_posix(),**{k:v for k,v in read(p).items() if k!="by_game"})
                           for p in sorted(raw.glob("leader-visits-*.json"))]
    data["leader_focused"]=[dict(source=p.relative_to(lab).as_posix(),**{k:v for k,v in read(p).items() if k!="by_game"})
                            for p in sorted(raw.glob("leader-focused-*.json"))]
    data["leader_policy_effects"]=[dict(source=p.relative_to(lab).as_posix(),**read(p)) for p in sorted(raw.glob("effect-leader-*.json"))]
    if (raw/"arena-platform-parity.json").exists():
        data["arena_platform_parity"]=read(raw/"arena-platform-parity.json")
    data["synchronized_timings"]=[]
    for p in raw.glob("swb-research-*/results/*timing*.json"):
        data["synchronized_timings"].append(dict(source=p.relative_to(lab).as_posix(),evidence=read(p)))
    rust=raw/"rust-final.log"
    if rust.exists():
        data["rust_tests_passed"]=sum(int(n) for n in re.findall(r"test result: ok\. (\d+) passed",rust.read_text(encoding="utf8",errors="replace")))
    from information_evidence import collect_information
    data['information_evidence']=collect_information(lab)
    return data

def paragraphs(data):
    lines=["","### 规则记忆、战术与复现","","复苏按费用和被破坏随从的出现次数抽样。588 局中有 3,775 次合法出牌涉及这一规则。最近 24 个事件给出的候选分布有 1,542 次与整局历史不同（40.85%）。保留墓场最近 32 条的身份和进入原因后仍有 9 次不同（0.24%）。从公开破坏事件累计的身份次数在 3,775 次查询上均匹配，其中额外检查了 180 次实际召唤。这个比例衡量候选分布；胜率的影响仍待配对实验。[原始记录](raw/reanimation-memory.json)",""]
    cp=data["cross_process"]
    if len(cp)>1:
        consistent=len({(r["decisions"],r["games"],r["trajectory_sha256"]) for r in cp})==1
        lines.append(f"三个独立 Windows 进程使用相同种子，每次完成 {cp[0]['games']:,} 局、{cp[0]['decisions']:,} 个决策。对照游戏 API 与批量 API 的轨迹摘要{'一致' if consistent else '出现差异'}。同一 CPU 的短程连续与恢复训练权重逐项相等。两台 T4 在第 64 次更新处交接，重叠日志从第 65 至 99 次更新的九项非计时指标一致，第 100 次起出现分歧。GPU 长程精确复现仍待定位。[引擎轨迹](raw/cross-process-1.json) · [CPU 恢复](raw/resume-equality.json) · [T4 恢复](raw/colab-resume-parity.json)")
    if "reanimation-memory-pair" in data:
        lines+=["","两局均只发生一次公开战斗死亡，随后各自连续结束回合，己方累计出现 32 次爆牌。再次出牌前，两个旧输入的 2,816 个字节、合法动作和可选分支全部相等。同样的「混沌诅咒」复苏分支却分别召回不屈的剑斗士与铁甲骑士。v5 在双方各保留最多 16 种死亡身份、次数和完整性标识，只增加 140 字节，能在出牌前区分这两局。Game 与 BatchEnv 共用此投影。[反例及实际召唤](raw/reanimation-memory-pair.json)"]
    if "death-encoding-overhead" in data:
        test=data["death-encoding-overhead"]["evidence"];stat=test["counts"]
        lines+=["",f"在 {test['total_v5_games']:,} 局、{test['total_v5_decisions']:,} 个决策上，{stat['directional_observations']:,} 个双方统计中有 {stat['omitted_identity']:,} 次超过 16 个身份，截断标志可见。相同新版二进制上交替测试旧宽度和扩展宽度，批环境步进时间的配对中位比为 {test['median_ratio']:.3f}。该计时排除神经网络；完整 PPO 训练需另测。[覆盖和计时原始数据](raw/death-encoding-overhead.json)"]
    if "rule-probe-results" in data:
        import statistics
        probe=data["rule-probe-results"]["evidence"]
        lines+=["","在 1,470 局实战轨迹中抽取 8,902 个可打出复苏卡的决策。冻结 1M Tiny，用同宽读出头预测复苏身份的概率分布，训练、选轮次和最终评估按整局种子分开。以下为三个读出头种子的测试中位数。[划分与全部分数](raw/rule-probe-results.json)","","| 可读信息 | 交叉熵 | 总变差 | 非空复苏池总变差 |","|---|---:|---:|---:|"]
        for kind,label in [("blind","原 Tiny 的全局向量"),("current_grave","加最近 32 条墓场中的死亡记录"),("public_deaths","加整局公开死亡次数的有界投影")]:
            rs=[r for r in probe["rows"] if r["input"]==kind]
            med=lambda case,k:statistics.median(r[case][k] for r in rs)
            lines.append(f"| {label} | {med('test','log_loss'):.3f} | {med('test','total_variation'):.3f} | {med('nonempty_test','total_variation'):.3f} |")
    if "value-collision" in data:
        lines+=["","再把敌方领袖设为 1 血，早期死者分别为须臾剑士与铁甲骑士。穷举全部本回合合法延续，同一个 v4 输入对应 17 条斩杀与 0 条斩杀。这直接证明了该投影会丢掉改变战术价值的信息。[完整枚举](raw/value-collision.json)"]
    if "rule-probe-results-paired" in data:
        paired=data["rule-probe-results-paired"]["evidence"]["paired_log_loss_difference"][0];left,right=paired["cluster_bootstrap_interval"]
        lines+=["",f"在同一组 {paired['games']} 局留出牌局、三个读出头种子上，公开死亡统计相对带原因墓场的平均交叉熵差为 {paired['mean_delta']:.4f}，按局重抽样区间 [{left:.4f}, {right:.4f}]。直接按规则解码时，两种输入分别在 1,735 次中出错 0 次和 2 次。准确编码恢复了稀有战术分支，而在常见复苏局面上的平均增益较小。[分组重抽样](raw/rule-probe-results-paired.json) · [规则解码](raw/rule-decoder-holdout.json)"]
    if data["cuda_replay"]:
        check=data["cuda_replay"][-1];d=check["evidence"]
        matches=[r for r in d["rows"] if r.get("success") and r.get("max_weight_absdiff")==0 and r.get("max_optimizer_tensor_absdiff")==0 and r.get("env_digest_equal")]
        lines+=["",f"在同一台 T4 上独立重启进程，恢复后的 {d['half_updates']*d['decisions_per_update']:,} 个 FP16 决策有 {len(matches)}/{len(d['rows'])} 种配置达到最终权重、优化器逐张量及环境摘要相等。测试包含默认设置和严格确定性设置，跨实例 BF16 的长程分歧仍单独保留。[同机 CUDA 恢复]({check['source']})"]
    zoe=data.get("zoe-v6-constructed")
    if zoe:
        z=zoe["evidence"]
        lines+=["",f"龙族牌组的佐伊在两个真实结算分支中都使用过一次爆能。对手在同一局面的下一次攻击，分别会造成零伤害或直接获胜。攻击者的 v5 全部 {z['bytes']:,} 字节与合法掩码完全相同。v6 按到期时点编码每位主战者的伤害加法项与免疫，多 32 字节；这个反例只改变第 {z['v6']['changed_offsets'][0]} 号字节（从 0 起算）。两副 40 张构筑都通过正常验证，起点为导入残局。[完整指令与结果]({zoe['source']}) · [字段及限制](engine/pov-v6/README.md)"]
    v6check=data.get("v6-validation")
    if v6check and v6check["evidence"]["complete"]:
        games=data["v6-1000-games"]["evidence"];privacy=data["hidden-world-interventions-v6"]["evidence"]["counts"]
        lines+=["",f"v6 在 {games['games']:,} 局、{games['decisions']:,} 个行动上逐步比对 Game 和 BatchEnv；视角、掩码、决策者和奖励全部一致。另做 {privacy['hidden_pairs']:,} 次静态隐藏世界干预，观察者输入和完整披露一致，拥有者正对照全部变化。唯一王者·别西卜连续两次入场获得永久 +2 受伤，三点普通攻击实际结算为五点。[验收收据]({v6check['source']}) · [双入口记录](raw/v6-1000-games.json) · [实际卡牌测试](raw/v6-additive.log)"]
    belief=data.get("opening-belief-20k")
    if belief:
        b=belief["evidence"];p0,half,p1=b["policies"]
        lines+=["",f"同样看到龙族首回合结束，对方有无两费牌的后验取决于其行动策略。双方都保留全部起手，巫师先手直接结束，龙族此时有 {b['opening_hand_at_dragons_first_main_action']} 张牌。固定牌表中有 {b['two_cost_copies']} 张两费牌。分别让龙族持有两费牌时以 0%、50%、100% 的概率开启额外 PP，其余情况结束回合。每个条件重放相同的 {b['eligible_per_policy']:,} 个正常开局。条件于观察到结束回合，龙族有两费牌的精确概率依次为 {p0['theory']['end']['two']:.1%}、{half['theory']['end']['two']:.1%}、{p1['theory']['end']['two']:.1%}；最后一种条件下龙族持有佐伊的概率由 {p1['theory']['prior']['zoe']:.1%} 上升至 {p1['theory']['end']['zoe']:.1%}。这是对已知对手策略的受控实验。训练策略和人类玩家的行动似然仍需估计。[真实行动、样本频率和精确后验]({belief['source']})"]
    joint=data.get("deck-joint-4k")
    if joint:
        d=joint["evidence"];row=next(r for r in d["rows"] if r["hidden_draws"]==3)
        lines+=["",f"还验证了公开信息中的联合约束。终极之罪·深渊之主把牌堆公开替换为四种牌，张数为 3、3、3、1。对手连续私下抽三张后，观察者能保证的每种牌单独下界均为零，但剩余七张牌共同至少包含三种。即使预先限定这四种牌，单卡下界与牌堆大小容许 {row['marginal_lower_plus_size_support']} 种计数组合，完整公开历史只容许 {row['exact_joint_support']} 种。{d['seeds']:,} 个引擎种子中这 {row['seen_joint_outcomes']} 种均出现，此时观察者的完整审计、v6 与掩码只有一种字节签名。此牌在七副训练牌组之外。[闭式分布与逐种抽样]({joint['source']})"]
    parity=data.get("arena_platform_parity",{}).get("arms",[])
    if parity:
        lines+=["","同一检查点在 Windows CPU 上按完全相同的七副牌、机会种子、换边和对手重新评估，并与已完成的 T4 逐局记录比对。终局得分与步数都相同仍不足以证明每个中间动作相同。[配对原始记录](raw/arena-platform-parity.json)","","| 复测 | 对局 | 两平台得分均值（T4 / CPU） | 胜负或和局变化 | 步数变化 | 得分和步数均相同 |","|---|---:|---:|---:|---:|---:|"]
        for row in parity:
            lines.append(f"| [{row['label']}]({row['source_cpu']}) | {row['games']} | {row['gpu_score']:.2%} / {row['cpu_score']:.2%} | {row['games_different_outcome']} | {row['games_different_event_count']} | {row['games_agree_on_both']} |")
    leader_visits=data.get("leader_visits",[])
    if leader_visits:
        lines+=["","在正常构筑、未经干预的开局中另行统计对手具有正伤害免疫的机会。最近事件判断要求对手最大生命为 1，且最近 24 个事件存在本回合或上回合打出的佐伊。直接攻击免疫目标仍可能触发有益能力。","",
                "| 采样策略 | 对局 | 有保护的局 | 决策 | 对手有保护 | 可打脸且有保护 | 实际打脸 | 仅看生命上限的误报 | 看生命与最近事件的漏报 |","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for row in leader_visits:
            v=row["totals"];name=Path(row["source"]).stem.removeprefix("leader-visits-")
            lines.append(f"| [{name}]({row['source']}) | {row['games']} | {row['games_with_protection']} | {v['decisions']:,} | {v['opponent_protected']} | {v['protected_face_legal']} | {v['face_selected_into_protection']} | {v.get('maxhp_one_fp',0)} | {v.get('maxhp_one_and_recent_zoe_fn',0)} |")
    focused=data.get("leader_focused",[])
    if focused:
        lines+=["","另取含龙族或莉洁娜复仇者的 24 个有序牌组对，每对 16 局，观察哪些决策实际能使用主战者伤害修正。这里提高了相关牌组的抽样比重，单独列出。","",
                "| 采样策略 | 对局 | 全部决策 | 有多个动作 | 免疫决策 | 永久加伤决策 | 可打脸且目标有永久加伤 |",
                "|---|---:|---:|---:|---:|---:|---:|"]
        for row in focused:
            t=row["totals"];label=Path(row["source"]).stem.removeprefix("leader-focused-")
            lines.append(f"| [{label}]({row['source']}) | {row['games']} | {t['decisions']:,} | {t['multi_action']/t['decisions']:.1%} | {t['opponent_protected']} | {t['opponent_additive_positive']} | {t['additive_face_legal']} |")
    effects=data.get("leader_policy_effects",[])
    if effects:
        lines+=["","在同一批真实可攻击主战者的局面中，仅屏蔽对手对应的一个主战者修正字段，再次运行同一策略。下表按局等权，给出读取真实修正时打脸概率的变化，单位为百分点。此干预衡量策略对输入字段的响应。","",
                "| 模型 | 公开修正 | 局面数 / 局数 | 打脸概率差 | 逐局重抽区间 | 贪心动作变化数 |","|---|---|---:|---:|---:|---:|"]
        for result in effects:
            label=Path(result["source"]).stem.removeprefix("effect-")
            for row in result["rows"]:
                lo,hi=row["equal_game_bootstrap_95"]
                lines.append(f"| [{label}]({result['source']}) | {row['effect']} | {row['decisions']} / {row['games']} | {100*row['equal_game_mean_face_probability_delta']:+.3f} | {100*lo:+.3f} 至 {100*hi:+.3f} | {row['greedy_actions_changed']} |")
    order=data.get("board-order-readout")
    if order and order["evidence"]["complete"]:
        u=order["evidence"];visible=[x["heldout"] for x in u["results"] if x["mode"]=="visible"]
        masked=[x["heldout"] for x in u["results"] if x["mode"]=="masked"]
        f=data["board-order-frozen"]["evidence"]["models"]
        delta=max(x["max_legal_logit_delta"] for x in f)
        lines+=["","### 场上左右位置会决定哪张牌进入手牌","",
                f"在 {f[0]['pairs']} 对由引擎实际结算的残局中，交换两个随从的位置会改变最后一个手牌空位的归属。来源是同时死亡时按棋盘顺序处理的谢幕曲。交换前后，原始输入保留位置，但原 Tiny 与 Small 的全局表示具有场上置换不变性，实测所有合法动作分数的最大变化只有 {delta:.2g}。 [规则与结果](raw/board-order-pairs.json) · [冻结输出](raw/board-order-frozen.json)","",
                f"冻结 1M Tiny 主干，用两个职业、{u['train_pairs']} 对训练、{u['val_pairs']} 对选择检查点、{u['test_pairs']} 对留出检验。对照两组参数形状相同，施加到五个场上位置的可训练向量仅在可见组生效。三次读出初始化在留出集的分类正确率分别为 "+ "、".join(f"{v['accuracy']:.1%}" for v in visible)+"；屏蔽组为 "+"、".join(f"{v['accuracy']:.1%}" for v in masked)+f"。该结论限定于这两类竞争同一手牌槽的互动。完整对局能力另由冻结对手衡量。[逐种子读出]({order['source']})"]
    visits=data.get("on_policy_memory",[])
    if visits:
        lines+=["","换成训练策略后，访问局面的分布也会改变。下表在同一组开局种子上抽样双方行动，分母为当前可打出含复苏操作卡的决策。","","| 自博弈行动策略 | 总决策 | 可打出 | 实际选择该类卡 | 最近 24 事件出错 | 带原因墓场出错 | v5 出错 |","|---|---:|---:|---:|---:|---:|---:|"]
        for r in visits:
            s=r["stats"];label=Path(r["source"]).stem.removeprefix("reanimation-visit-")
            lines.append(f"| [{label}]({r['source']}) | {s['decisions']:,} | {s['queries']:,} | {s['chose_containing_card']:,} | {s['last_24_events_mismatches']:,} | {s['typed_32_graveyard_mismatches']:,} | {s['v5_mismatches']:,} |")
    rows=data["tactical_stress"]
    if rows:
        lines+=["","固定残局集由 12 种模板各生成 20 个可解变体。穷举引擎核定七步内当回合取胜的全部首着。按模板等权统计，变体彼此相关。策略采用最高分合法动作，概率质量衡量分给全部制胜首着的概率。","","| 检查点 | 制胜首着 | 制胜首着概率质量 | 实现整条斩杀 |","|---|---:|---:|---:|"]
        for r in rows:
            s=r["summary_equal_family"];name=Path(r["source"]).stem.removeprefix("stress-")
            lines.append(f"| [{name}]({r['source']}) | {s['first']:.2%} | {s['mass']:.2%} | {s['complete']:.2%} |")
    natural=data.get("natural_bank");policies=data.get("natural_policies",[])
    if natural and policies:
        n=natural["stats"]
        lines+=["","### 从正常对局中找出的当回合斩杀机会","",
                f"两种固定策略在七副合规牌组上各打 392 局。{n['games']} 个独立开局中，每局最多取第一个找到真实攻击斩杀线路的局面，共 {n['accepted']} 个。每条证据最多四次攻击，另用原引擎从相同局面重放至胜利。每次换策略均从开局重建，逐项核对视角与掩码；策略仍可使用全部合法动作，在八个决策内赢下当回合即记成功。搜索限制与真实隐藏世界可能影响见证，这个分母只衡量已找到机会中的把握率。[机会和重放前缀]("+natural["source"]+")","",
                "| 冻结策略 | 全部 | 一次攻击可赢 | 至少两次攻击 | 起始不能直接攻击领袖 |","|---|---:|---:|---:|---:|"]
        for item in policies:
            name=Path(item["file"]).stem.removeprefix("natural-")
            def cell(label):
                m=item["summary"].get(label)
                return f"{m['solved']}/{m['cases']} ({m['rate']:.1%})" if m else "无样本"
            lines.append(f"| [{name}]({item['file']}) | {cell('all')} | {cell('single_attack')} | {cell('multiple_attacks')} | {cell('face_initially_blocked')} |")
    repair=data.get("small-scale-recovery")
    if repair:
        q=repair["evidence"]
        lines+=["","### FP16 长训中断与恢复","",
                f"Small 首次长训在完成第 {q['last_logged_update']} 次更新（{q['last_logged_steps']:,} 个决策）后出现非有限梯度范数。最后的完整检查点位于第 {q['durable_update']} 次更新（{q['durable_steps']:,} 个决策）。本地 SHA-256 与分块传输收据一致，{q['finite_model_opponent_and_adam_tensors']} 份模型、冻结对手及优化器张量全部有限。从种子重放 {q['commands_replayed']:,} 个动作，复原全部 {q['actor_views_reconstructed']} 个环境的视角和合法掩码。上次保存时 FP16 损失倍数为 {q['scaler']['scale']:,.0f}。失败的原始 minibatch 未保存，无法事后唯一确定原因。[恢复收据]({repair['source']}) · [原始错误](raw/swb-research-1209-151913/results/scale-learn.log)",
                "修正后的训练器对有限前向损失、反向溢出的同一 minibatch 降低缩放倍数并重新计算，最多八次。CPU 和 RTX 3050 的定向测试均从 262,144 退到 32,768，产生恰好一次 Adam 更新，参数和一、二阶矩逐项等于低倍数对照；非有限前向或持续非法梯度仍会停止。[测试](test_amp_recovery.py) · [本地测试结果](raw/trainer-amp-suite.log)"]
        for s in data["paid_scale_recovery"]:
            lines.append(f"T4 续训日志已记录 {s['updates']} 次 PPO 更新、{s['verified_optimizer_steps']:,} 次实际优化器更新、{s['scaler_backoffs']} 次缩放回退。最近一次更新编号 {s['last_update']}，缩放倍数 {s['last_scale']:,}。[逐次记录]({s['source']})")
    if data["public_search_arenas"]:
        lines+=["","### 对抗仅使用玩家视角的搜索对手","",
            "冻结对手只接收决策方的披露记录、v6 和合法动作。它用公开牌组假设重建简化局面，显式选项、无法重建的领袖修正及合法动作不一致时回退到固定控场规则。七副牌组交叉组成的 49 对隐藏世界中，公开输入、重建和动作全部一致。下表的得分属于左列策略，平局计半分。控场资格测试与模型评测使用独立的机会种子，模型之间使用相同种子。[对手的输入边界](public_search.py) · [隐藏信息测试](raw/public-search-contract.json)","",
            "| 被测方 | 局数 | 胜／平／负 | 得分及配对 95% 区间 | 达到评测步数上限 |","|---|---:|---:|---:|---:|"]
        for item in data["public_search_arenas"]:
            lo,hi=item["paired_95"];label=Path(item["source"]).stem.removeprefix("public-arena-")
            lines.append(f"| [{label}]({item['source']}) | {item['games']} | {item['wins']}/{item['draws']}/{item['losses']} | {item['score']:.1%} [{lo:.1%}, {hi:.1%}] | {item['arena_cap']} |")
    from information_evidence import information_paragraphs
    lines.extend(information_paragraphs(data['information_evidence']))
    return lines
