"""Render cross-interface information-set and optional redraw trial evidence."""
import json


def collect(raw):
    data={}
    for name in ("live82-validation","live-export-before","live-export-after","live-export-history-before","live-export-history-after",
                 "burn-visibility-sensitivity","redraw-count-before","redraw-count-after","redraw-count-prediction","pov9-validation",
                 "redraw-response-results","redraw-response-verification","redraw-information-game",
                 "live-zone-guarantees","clock-rehearsal-results","clock-rehearsal-transfer","clock-rehearsal-frozen-opponents",
                 "matched-scale-results","matched-scale-budgets","recurrent-rule-bank","recurrent-rule-results","hidden-hand-sequence-results",
                 "resume-10m-training","resume-10m-migration","migration-10m-v9-qualification","cross-gpu-restoration",
                 "auxiliary-prior-calibration","belief-strategy-transfer","arena-population","arena-precision","runecraft-progress",
                 "official-history-window","pov9-private-menu-before","pov91-private-menu","pov91-validation",
                 "migration-10m-v91-qualification","current-batch-results"):
        path=raw/(name+".json")
        if path.is_file():
            full=json.loads(path.read_bytes())
            data[name]={k:v for k,v in full.items() if k not in ("cases","examples","test_commands","excluded","memory","geometry","ordinary_games","tested_cases","screening")}
            if name=="clock-rehearsal-results":
                data[name]["training"]={arm:{k:v for k,v in row.items() if k!="candidates"} for arm,row in full["training"].items()}
            if name=="redraw-information-game":
                rows=full["tested_cases"]
                data[name]["heldout_terminals"]=sum(r["held_terminals"] for r in rows)
                data[name]["average_difference"]=sum(r["delta"] for r in rows)/len(rows)
                data[name]["results"]=[{k:r[k] for k in ("counts","public_plan","blind_plan","test_with","test_without","delta","paired_chance_95","truncations")} for r in rows]
            if name.startswith("live-export-history"):
                data[name]["results"]={k:{n:v for n,v in z.items() if n!="first_examples"} for k,z in full["results"].items()}
    return data


def section(d):
    lines=[]
    if "live82-validation" in d:
        b=d["live-export-history-before"]["results"];a=d["live-export-history-after"]["results"]
        old=sum(r["exports_differ"] for r in b.values());new=sum(r["exports_differ"] for r in a.values());total=sum(r["pairs"] for r in a.values())
        test=d["live82-validation"]
        lines+=["","### 同一个玩家视角的多个入口","",
            f"同一个玩家、同一个模拟种子、相同的可见历史。原生 live_view 却能区分 {old}/{total} 对正常对局变体，还能区分 8/8 对被秘密融合的材料。572 对来自把初始清单的录入次序直接导出，21 对来自墓场和已展示牌里的私密爆牌。修订后两批都降为零（正常组 {new}/{total}）。搜索重建保留未知张数、墓场位置和可证明的手牌身份。训练行动者使用独立的打包输入。[普通对局前](raw/live-export-history-before.json) · [普通对局后](raw/live-export-history-after.json) · [融合前](raw/live-export-before.json) · [融合后](raw/live-export-after.json)","",
            f"在这版构建上重跑 {test['rust_passed']} 项 Rust、{test['python_passed']} 项原生 Python、{test['trainer_passed']} 项训练回归，卡牌验收 156 张／270 场景／732 次执行；1,001 局双入口合计 {test['decisions']:,} 个决策。同一时机未开启公开历史记录时，未知库存不会从真实牌库补全。新格式的导入可以保留显式给出的保证张数。[验收和补丁](raw/live82-validation.json)"]
    if "burn-visibility-sensitivity" in d:
        data=d["burn-visibility-sensitivity"]["results"];matched=sum(x["qualified"] for x in data.values())
        lines+=["",f"若普通客户端也向对手显示爆掉的牌名，{matched}/1,240 对样本仍然具有相同历史。所有 572 对己方牌序样本保留，原路线在 10 对中的真实失败仍可重现。官方资料说明九张上限；对手的实际显示仍缺配对录像。[更强披露实验](raw/burn-visibility-sensitivity.json) · [官方战斗说明](https://shadowverse-wb.com/en/system/cardbattle/battle/)"]
    if "redraw-count-prediction" in d:
        pred=d["redraw-count-prediction"];p=pred["results"]
        lines+=["","### 换牌张数可以提供多少新信息","",
                f"{d['redraw-count-before']['stats']['viewer_roots']} 个正常开局视角分别改变对手的 16 种换法，共 6,272 条真实分支。旧审计、v8 和决定方的合法掩码在同一视角内完全相同。实战攻略使用换牌张数推测对方起手；本实验明确约定只有双方确认后才告知张数。客户端显示时点仍需普通对局双视角核对。[旧输入](raw/redraw-count-before.json) · [实战资料](https://note.com/namipika_svwb/n/n57eaa9962e61?hl=en)","",
                f"使用 {pred['training_openings']:,} 个起手拟合预测，在 {pred['heldout_openings']:,} 个独立起手、{pred['heldout_branches']:,} 个真实换牌分支上结算。下表预测对手换后是否留有印刷费用不超过二的随从。Brier 误差越低越好。终局项使用同一分支双方继续固定控场策略所得的真实胜负。[估计方法、全部职业与计数](raw/redraw-count-prediction.json)","",
                "| 对手换牌策略 | 只给对手职业 | 并给张数 | 手牌误差减少（95% 配对区间） | 终局误差减少 |","|---|---:|---:|---:|---:|"]
        labels={"uniform":"均匀选择子集","board":"固定控场","retain_cheap_follower":"只保留低费随从","small10m_greedy":"Small 10M 最高分","small10m_sampled":"Small 10M 采样"}
        for k,z in p.items():
            r=z["hand"];lo,hi=r["paired_95"]
            lines.append(f"| {labels[k]} | {r['brier_without']:.5f} | {r['brier_with']:.5f} | {r['improvement']:+.5f}（{lo:+.5f} 至 {hi:+.5f}） | {z['terminal']['improvement']:+.5f} |")
    if "pov9-validation" in d:
        q=d["pov9-validation"]
        lines+=["",f"可选 v9 保留 v8 原来的 3,172 字节，增加两字节，区分未知和已知换零至四张。两个入口在 {q['games']:,} 局／{q['decisions']:,} 步逐字相同。旧 v8 轨迹摘要、座位、掩码和终局奖励均与修订前相同。已默认训练的 Small 未接入该可选字段。[双方确认、导入与重置的测试](raw/pov9-validation.json) · [原生双接口](raw/pov9-parity.json) · [换牌子集](raw/redraw-count-after.json)"]
    if "pov91-validation" in d:
        q=d["pov91-validation"];w=d["pov91-private-menu"]
        lines+=["","### 谁可以知道对手打开过融合菜单","",f"从 8 个合法开局出发，让持牌方直接结束回合，或额外打开、取消秘密融合菜单 31 次再结束。对手在全部 496 个额外命令上都没有收到新事件。轮回对手时，其整段可见历史、真实输入、掩码、候选动作语义逐项相同。旧的非行动者观测在 8/8 个开局能通过全局阶段字节识别菜单。修订后为 {w['leaked_mid_menu']}/8，持牌方仍可见并选择材料，确认后手牌数照常公开。原 PPO 只读取决策方。修订保留原大小与行动方轨迹哈希，重跑 {q['rust_passed']} 个 Rust、{q['python_passed']} 个原生 Python、{q['trainer_passed']} 个训练测试及 156 张／270 场景／732 次卡牌执行。[修订前](raw/pov9-private-menu-before.json) · [修订后](raw/pov91-private-menu.json) · [完整验收](raw/pov91-validation.json) · [可应用补丁](engine/pov-v91/manifest.json)","",
                "另一个泄露只需错误地选择历史窗口的时钟。按最近 60 个引擎命令驱逐事件，哪怕先过滤掉所有私密载荷，对手依然能在 8/8 个相同信息集里区分这两条路径。按对手实际收到的披露事件推进窗口，两条历史在 8/8 中完全一致。复用带状态的策略、搜索和轨迹导出时，同样需要按接收者自己的信息更新。[真实合法命令重放](private_menu_clock.py)"]
    if "official-history-window" in d:
        q=d["official-history-window"]
        lines+=["","### 客户端能回查多少信息","",f"官方帮助区分最近 60 个行动的客户端日志、双方已使用卡、双方已破坏卡和部分能力的统计页。另用 {q['games']} 个留出正常对局检验复苏(2)的 {q['heldout_opportunities']:,} 次机会。下表是只保留对应历史后执行卡面规则，与完整历史相比产生不同随机分布的次数。客户端行动的粒度仍需界面实测。[官方帮助](https://shadowverse-wb.com/en/help/) · [正式栏目与内容哈希](raw/official-history-contract.json) · [逐机会结果](raw/official-history-window.json)","",
                "| 保留的信息 | 产生不同分布的机会 |","|---|---:|"]
        for k,label in (("24_events","24 个披露事件"),("60_events","60 个披露事件"),("128_events","128 个披露事件"),("256_events","256 个披露事件"),("60_engine_commands","60 个引擎命令跨度内的披露事件"),("entire_disclosed_history","完整可见历史")):
            lines.append(f"| {label} | {q['results'][k]['wrong']:,} / {q['heldout_opportunities']:,} |")
    if "redraw-response-results" in d:
        q=d["redraw-response-results"];t=q["splits"]["heldout"];lo,hi=q["paired_95"]
        lines+=["",f"把预测继续推进到实际出牌。对手固定保留全部低费随从，双方其余行动沿用同一控场策略。在开场前六个半回合，观察者首次有两种不同牌名可正常打出时，按每个首着打到真实终局。留出 {t['openings']:,} 次开局中有 {t['roots']:,} 次符合条件、{t['terminal_branches']:,} 条真实续局。读出相对强的换牌信号后，对相同机会的终局得分差为 {100*q['delta']:+.2f} 个百分点（95% 区间 {100*lo:+.2f} 至 {100*hi:+.2f}）。两组实际选择不同的有 {q['different_actions']} 次，改变终局得分 {q['changed_reward']} 次。该检验只覆盖约定行为和早期普通出牌。[预登记](raw/redraw-response-design.json) · [逐局首着与胜负](raw/redraw-response-results.json)"]
    if "redraw-response-verification" in d:
        v=d["redraw-response-verification"]
        lines+=["",f"使用 v9 重新载入两个读出的权重，独立重放留出集中两套选择涉及的 {v['physical_terminal_replays']:,} 条不同续局、{v['replay_decisions']:,} 个决策，并在 {v['public_count_root_views']:,} 个根局面核验每一座位的换牌字段。结算与原始数据有 {v['mismatches']} 处不一致。[复核记录](raw/redraw-response-verification.json)"]
    if "redraw-information-game" in d:
        q=d["redraw-information-game"];c=q["counts"]
        lines+=["",f"再从普通开局中选出原固定续局曾对首着敏感的 {q['screened']} 个机会，构造两条完整旧视角和所有合法动作含义都相同的历史。在 {c['different_redraw_count']} 个满足“旧视角相同、公开换牌张数不同”的对照中，{q['roots_found']} 个根局面在发现时随机流下出现互斥最佳首着。预定取最先入选的 {q['confirmed']} 个，各以等权两世界和 32 条新随机流拟合首着，再在每个世界 128 条留出随机流逐个结算候选首着。合计 {q['heldout_terminals']:,} 条留出终局。可见组减盲组等权平均 {100*q['average_difference']:+.2f} 个百分点。逐根区间均覆盖零，原随机流下的动作冲突不足以证明预期胜率增加。这里改变了换牌信号与暗手的条件联系，结果只适用于指定两世界先验和后续策略。[搜索、预登记和两世界收益矩阵](raw/redraw-information-game.json)"]
    if "live-zone-guarantees" in d:
        q=d["live-zone-guarantees"]["counts"]
        lines+=["","### 实战可知牌与真实区域逐项核对","",f"另起 {q['game_pairs']} 对普通对局；一份记录玩家知识，另一份关闭历史记录，双方始终执行相同的 {q['physical_decisions']:,} 个合法命令。在两个观察者、两个持有者及两种记录模式下核对了 {q['zone_checks']:,} 个区域视角。所有明示的 {q['hand_guarantees']:,} 份手牌和 {q['deck_guarantees']:,} 份牌库身份保证均可在相应实物区找到。{q['hidden_grave_slots']:,} 个未知墓场位置保留了可见张数。重复观察同一张实体会重复计数；这里检验已公布保证的正确性，不能证明知识推理完备。[种子、口径与哈希](raw/live-zone-guarantees.json)"]
    if "clock-rehearsal-results" in d:
        q=d["clock-rehearsal-results"];w=q["summary"]["won"];n=w["counts"];t=q["ordinary_counts"]
        lines+=["","### 保留普通打法后，公开时钟还能学到多少","",f"保留父策略，分别训练可见或遮挡阶段的同规模小头。训练同时使用 {t['train']['sampled']:,} 个普通局面约束动作分布，按独立开发集选正则强度。另一批 {w['games']} 个真实残局窗口内，父模型完成当回合斩杀 {n['parent']} 次，遮挡组 {n['masked']} 次，可见组 {n['visible']} 次。可见组相对遮挡组提高 {100*w['delta']:.2f} 个百分点（按局面配对的 95% 区间 {100*w['paired_95'][0]:.2f} 至 {100*w['paired_95'][1]:.2f}）。未在该窗口取胜的样本还可能在之后获胜。[协议](raw/clock-rehearsal-design.json) · [三组逐局与权重](raw/clock-rehearsal-results.json)"]
    if "clock-rehearsal-transfer" in d:
        c=d["clock-rehearsal-transfer"]["changes"];v=c["visible"];m=c["masked"]
        lines+=["",f"三套策略又各打 {v['games']} 局同开局换边的普通完整对局，对手固定控场。父模型得分 {v['score_parent']:.2%}，遮挡组 {m['score_later']:.2%}，可见组 {v['score_later']:.2%}。可见组相对父模型 {100*v['delta']:+.2f} 个百分点，95% 区间 {100*v['paired_95'][0]:+.2f} 至 {100*v['paired_95'][1]:+.2f}。比较对象、正常局面开发种子和评测种子均可复查。[普通终局与区间](raw/clock-rehearsal-transfer.json)"]
    if "clock-rehearsal-frozen-opponents" in d:
        q=d["clock-rehearsal-frozen-opponents"]
        for name,r in q["changes"].items():
            lines+=["",f"使用另外的正常开局，对冻结的 {name} 策略各打 {r['games']} 局，可见组和父模型得分分别为 {r['score_later']:.2%} 和 {r['score_parent']:.2%}，配对差 {100*r['delta']:+.2f} 个百分点，95% 区间 {100*r['paired_95'][0]:+.2f} 至 {100*r['paired_95'][1]:+.2f}。[冻结对手核查](raw/clock-rehearsal-frozen-opponents.json)"]
    if "recurrent-rule-bank" in d:
        q=d["recurrent-rule-bank"];c=q["coverage"]
        lines+=["","### 同规模 GRU、有限历史与公开规则登记","",f"重放原始独立牌局，逐字复原 {q['games']} 局中的 {q['rows']:,} 个能正常打出复苏(2)牌的机会。从完整的本人可见事件计算公开死亡记录，另一侧从原生打包输入解码登记表。登记表在 {c['native_registry_law_matches']:,} 个机会重构出相同的规则分布。若先截取最近 24 个事件，再执行相同规则，{c['recent_window_law_differs']:,} 次得到不同分布。每个机会平均已公开 {q['mean_visible_events']:.1f} 条事件，平均只有 {q['mean_death_tokens']:.2f} 次己方随从被破坏，与该问题直接相关。[输入、标签与哈希](raw/recurrent-rule-bank.json)"]
    if "recurrent-rule-results" in d:
        q=d["recurrent-rule-results"];sets=q["subsets"]
        lines+=["",f"同一套复苏(2)目标按整局拆成 {q['splits'][0]:,} 个训练、{q['splits'][1]:,} 个开发、{q['splits'][2]:,} 个留出机会。两套同规模 GRU 分别读近期、完整的己方死亡流。以相同的三个初始化和训练顺序拟合，另训练无循环的计数池化读出；零参数读出直接应用公开规则。交叉熵包含随机复苏身份的固有熵 {sets['all']['target_entropy']:.4f}，越低越好。下面的数字来自留出的 {q['heldout_games']} 局。[训练协议](raw/recurrent-rule-design.json) · [逐种子结果、权重哈希与配对区间](raw/recurrent-rule-results.json)","",
            "| 输入与读出 | 参数 | 全部机会平均交叉熵 | 合法候选非空的总变差 |","|---|---:|---:|---:|"]
        for name,label in (("recent24_GRU","最近 24 个披露事件，循环读出"),("full_GRU","完整公开死亡流，循环读出"),("native_register_DeepSets","公开死亡计数，无循环学习读出")):
            rows=q["learned"][name]
            lines.append(f"| {label} | {rows[0]['parameters']:,} | {sum(r['test']['all']['ce'] for r in rows)/len(rows):.4f} | {sum(r['test']['nonempty']['tv'] for r in rows)/len(rows):.4f} |")
        a=q["exact_register"];lines.append(f"| 公开登记表，直接执行规则 | 0 | {a['all']['ce']:.4f} | {a['nonempty']['tv']:.4f} |")
        p=q["paired_mean_seed_ce"]["full_GRU_minus_recent24_GRU"]["all"]
        lines+=["",f"相同循环架构读取完整流后，交叉熵差为 {p['difference']:+.4f}（按牌局重抽的 95% 区间 {p['paired_95'][0]:+.4f} 至 {p['paired_95'][1]:+.4f}）。这个任务有精确的公开充分统计量。是否需要循环状态处理其他牌和对手推断，仍须检验各自的决策任务。"]
    if "hidden-hand-sequence-results" in d:
        q=d["hidden-hand-sequence-results"]
        lines+=["","### 真实出牌先后能否改善未知手牌预测","","目标是从对手剩余的未知手牌里随机选一张，预测其身份。所有读出均可看到职业、公开区域、已知手牌、最近出牌计数与整局出牌计数；相同网络另外接收首符号、按身份排序的出牌流或真实先后的出牌流。排序组和时间顺序组接收同一批真实出牌且每个身份的次数完全相同。按整局留出并配对估计每张未知牌的平均交叉熵。独立的小型 4M 策略通过保存的实际动作序列重放。[预登记](raw/hidden-hand-sequence-design.json) · [完整测量与权重哈希](raw/hidden-hand-sequence-results.json)","",
            "| 训练行为 → 留出行为 | 未知牌槽 | 只给计数 | 同牌排序 | 原时间顺序 | 原顺序减排序，95% 区间 |","|---|---:|---:|---:|---:|---:|"]
        labels={"board":"控场","uniform":"均匀","small4m":"冻结 Small 4M"}
        for training,z in q["trained"].items():
            for testing,t in z["summary"].items():
                v=t["mean_nll"];s=t["comparisons"]["ordered_minus_sorted"];lo,hi=s["paired_95"]
                lines.append(f"| {labels[training]} → {labels[testing]} | {t['unknown_slots']:,} | {v['counts']:.4f} | {v['sorted']:.4f} | {v['ordered']:.4f} | {s['delta']:+.4f}（{lo:+.4f} 至 {hi:+.4f}） |")
        lines+=["","区间按职业对内的整局种子重抽，以未知牌槽数加权。网络在训练行为的开发集选训练轮数。隐藏手牌只用于目标；模型的输出是每个身份的边际概率，整手联合分布和这种预测对胜率的作用仍待验证。"]
    if "auxiliary-prior-calibration" in d:
        q=d["auxiliary-prior-calibration"]
        lines+=["","### 牌型估计怎样尊重开局先验","","在每一对可见起手完全相同的复仇者构筑中，实验等权选择两副牌。开局理论 Brier 误差为 0.25。通过 PPO 训练的牌型头在开局仍给出过强偏好，误差 0.2713。保存自己的开局输出，在之后的对数几率中扣除这项偏置，并在需要时加回赛制先验，便可让开场预测精确等于先验。另在独立拟合种子上估计斜率与截距，保留整局对照组测试。[事先固定的比较](raw/auxiliary-prior-design.json) · [0.1、0.5、0.9 三档先验与跨对手读出](raw/auxiliary-prior-calibration.json)","",
            "| 开局后，同分布留出 | 原辅助头 Brier | 扣除开局偏置 | 再用独立数据校准 |","|---|---:|---:|---:|"]
        for tag,label in (("uniform","均匀"),("board","控场")):
            r=q["results"][tag+"_to_"+tag]["0.5"]["later"]["metrics"]
            lines.append(f"| {label} | {r['raw']['brier']:.4f} | {r['centered']['brier']:.4f} | {r['calibrated']['brier']:.4f} |")
        lines+=["","三档先验通过对同一批可达世界按已知权重重新加权得到。这个实验使用冻结的辅助输出，策略不读取校准结果；天梯牌型频率、跨职业迁移与把信念反馈到出牌后的收益尚需单独验证。"]
    if "belief-strategy-transfer" in d:
        q=d["belief-strategy-transfer"]
        lines+=["","#### 学会识别牌表以后，出牌实际怎样改变","","同一对训练权重直接换边 448 局，带辅助任务一方得分 52.12%（48.88%–55.47%）。再把两份权重放入同一套既有 v6.2 评测，逐开局比较。下表报告各自对同一固定对手的得分差。直接对战使用修订规则，两批结果分别统计。[逐项配对、规则版本与模型摘要](raw/belief-strategy-transfer.json)","",
                "| 固定对手机会 | 局数 | 控制组 | 辅助组 | 配对差，百分点（95% 区间） |","|---|---:|---:|---:|---:|"]
        b=q["board"]
        for label,games,control,learned,delta,interval in [
            ("七副牌组的控场对手",b["games"],b["score_parent"],b["score_later"],b["delta"],b["paired_95"]),
            *[(label,q["mixtures"][tag]["games"],q["mixtures"][tag]["control"],q["mixtures"][tag]["learned"],q["mixtures"][tag]["delta"],q["mixtures"][tag]["paired_95"]) for label,tag in (("纯复仇者构筑","pure"),("未见复仇者混合构筑","novel"))]]:
            lines.append(f"| {label} | {games} | {control:.2%} | {learned:.2%} | {100*delta:+.2f}（{100*interval[0]:+.2f} 至 {100*interval[1]:+.2f}） |")
        z=q["tactics"]
        lines+=["",f"240 道固定战术题中，新解出 {z['gained']} 道，原来解得出而现在失败的有 {z['lost']} 道。收益集中在先用最小随从交换（净增 16）和先移除守护（净增 12）；保留稀缺费用（净减 11）与选择安全伤害来源（净减 6）出现退步。这些是题库计数。训练种子与构筑分布仍限制结论外推。"]
    if "matched-scale-results" in d:
        q=d["matched-scale-results"]
        lines+=["","### 等累计经验的 Tiny 与 Small 直接对战","","统计 Small 的得分。各里程碑双方累计引擎决策数完全相同。每个协议 224 局，职业对及开局种子配平并换边，双方运行相同的最新规则。两条既有训练路线的批大小、观测、精度与优化节奏不同，结果只比较这两份实际策略。[预登记](raw/matched-scale-design.json) · [逐协议收据](raw/matched-scale-results.json)","","| 累计决策／方 | 双方最高分 | 双方从策略采样 |","|---:|---:|---:|"]
        for row in q["results"].values():
            def display(p):
                return f"[{p['score']:.1%}（{p['ci'][0]:.1%}–{p['ci'][1]:.1%}）](raw/{p['file']})"
            lines.append(f"| {row['decisions_each']:,} | {display(row['plans']['greedy'])} | {display(row['plans']['sampled'])} |")
    if "matched-scale-budgets" in d:
        r=d["matched-scale-budgets"]["results"]
        tag=max(r["Small"]["levels"],key=lambda label:r["Small"]["levels"][label]["decisions"])
        a=r["Small"]["levels"][tag];b=r["Tiny"]["levels"][tag]
        lines+=["",f"在 {a['decisions']:,} 个引擎决策时，Small 与 Tiny 的累计学习方决策分别为 {a['learner_decisions']:,} 和 {b['learner_decisions']:,}，完成 {a['episodes']:,} 与 {b['episodes']:,} 局。Small 做了 {a['optimizer_steps']:,} 次实际 AdamW 更新，Tiny 做了 {b['optimizer_steps']:,} 次。Tiny 使用 {b['minibatch']} minibatch，Small 为 {a['minibatch']}，每个样本的 PPO 轮数同为 {a['epochs']}。这比单写“两边环境步数相同”更准确。数值已追溯到实际恢复的父检查点，并与两份存盘优化器的计数及对战权重哈希交叉核对。[经验量和更新量](raw/matched-scale-budgets.json)"]
    if "arena-population" in d:
        q=d["arena-population"]
        lines+=["","### 胜率对评测牌组分布有多敏感","","七副牌组中有两副复仇者，合计六个职业。原排程给 28 个无序对阵相同权重，双方使用同一套牌的比例为 25%。如果双方分别从七套牌中等概率取牌，该比例为 1/7。保留双方换边与同一个机会种子，对每个实际结果重加权。[四组原始比赛、权重与区间](raw/arena-population.json)","",
                "| 10M 的对手及出牌方式 | 原排程 | 七套牌独立等权 | 六个已覆盖职业独立等权 |",
                "|---|---:|---:|---:|"]
        for label,name in (("1M，最高分","10m_vs_1m_greedy"),("1M，双边采样","10m_vs_1m_sampled"),("6M，最高分","10m_vs_6m_greedy"),("8M，最高分","10m_vs_8m_greedy")):
            z=q["trials"][name]["weights"]
            lines.append("| "+label+" | "+" | ".join(f"{z[k]['score']:.2%}" for k in ("scheduled","uniform_decks","uniform_represented_classes"))+" |")
        lines+=["","比赛权重改变后，10M 相对 1M 的整体优势保持，10M 相对 8M 的区间仍跨过 50%。按己方牌组拆开，10M 用巫师对均匀分布的 1M 对手，最高分选择仅得 23.21%，采样为 32.14%。这个绝对得分同时受牌组强度和对手影响。让 1M、10M 在相同开局分别对同一控场对手，巫师得分的估计变化在两套最高分开局为 +7.1、−5.4 个百分点，在采样组为 +14.3 个百分点，三组同时区间均跨零。七套以外的构筑及天梯分布仍需独立评测。"]
    if "arena-precision" in d:
        q=d["arena-precision"]["results"]["late-small-10m-vs-8m"]
        z=q["options"][0]
        lines+=["",f"同一 10M 对 8M 的 {q['games']} 局估得标准误差 {100*q['standard_error']:.2f} 个百分点。按这批机会种子的组内方差作正态近似，检出 2 个百分点差异（双侧 5%、80% 功效）需要每个无序对阵约 {z['detection_chances_per_matchup']} 个新机会、两座位共 {z['detection_games']:,} 局；仅要求区间半宽约 2 个百分点约需 {z['ci_precision_games']:,} 局。若训练种子本身有变异，还要增加独立训练次数。[估计量与 2／3／5 个百分点规划](raw/arena-precision.json)"]
    if "runecraft-progress" in d:
        q=d["runecraft-progress"]
        if q["complete"]:
            z=q["results"];lo,hi=z["paired_95"]
            lines+=["",f"又在修订规则上固定对手为同一份 1M 权重，只更换操控巫师的模型。七副对手牌等权，各 12 个新机会种子，巫师同时在两个物理座位测试。各 {z['games_per_policy']} 局，1M 操控巫师得分 {z['score_1m']:.2%}，10M 得分 {z['score_10m']:.2%}，配对变化 {100*z['difference']:+.2f} 个百分点（95% 区间 {100*lo:+.2f} 至 {100*hi:+.2f}）。额外 {z['duplicate_replays']} 条相同策略重复轨迹的逐步动作摘要完全一致。巫师因先前拆分结果而选中；这些新机会独立于用来挑选它的数据。[先行登记](raw/runecraft-progress-design.json) · [逐局结果](raw/runecraft-progress.json)"]
    if "resume-10m-migration" in d:
        a=d["resume-10m-training"];b=d["resume-10m-migration"];r=b["results"]
        lines+=["","### 10M 检查点怎样迁移到修订规则","",f"读取正式 10M 检查点，原 v4b 引擎重放 {a['stored_actions']:,} 个在途命令，在 {a['archived_boundaries']:,} 个决策边界保存对照。原批量根摘要完全重现，512 个单局入口在最终观测、掩码和行动方上逐一等于原批入口。AdamW 的 {a['optimizer_moments']['exp_avg']:,} 个一阶矩和等量二阶矩全为有限数，逐参数优化步数 {a['optimizer_steps']:,}；冻结对手池与 CUDA 随机状态均在归档内。[原版本重建](raw/resume-10m-training.json)","",
            f"在修订后的 v9 引擎重放原命令并要求原 v4 输入宽度，{r['completed_action_prefix']}/512 局命令仍可走完，只有 {r['exact_endpoint_observation_mask_and_seat']}/512 个最终视角、掩码和座位完全匹配。露莉亚在修订后受击被破坏。原局稍后要求第 4 个场位的妖精攻击，修订局面的妖精已移到第 3 个场位，旧命令不合法。新规则训练应另起状态轨迹。[逐边界比较](raw/resume-10m-migration.json) · [修订前实际攻击](raw/resume-10m-witness-prior.json) · [修订后实际攻击](raw/resume-10m-witness-updated.json)"]
    if "migration-10m-v9-qualification" in d:
        q=d["migration-10m-v9-qualification"]
        lines+=["",f"训练器支持用同一小模型权重从修订引擎重新开局。16 个新环境的初始模型张量逐项相等，优化器、历史对手和局中命令从空开始。CPU FP32 实跑 {q['fresh_decisions']} 个新增决策、{q['new_optimizer_steps']} 个 AdamW 更新，断点前后与相同新局连续训练的权重、优化器与牌局摘要完全相同。新写出的检查点绑定可跨平台复核的规则源摘要；修改规则后直接续旧局会提前报错。严格续训同版本仍可用原 10M 检查点。[正式入口与负对照](raw/migration-10m-v9-qualification.json)"]
    if "cross-gpu-restoration" in d:
        q=d["cross-gpu-restoration"]
        if q.get("complete"):
            lines+=["",f"还在本地 {q['hardware']} 上用原生 v4b 从原 T4 的完整检查点恢复。保持 512 环境 × 16 步、两轮 PPO、512 minibatch 的原配置，新增 8,192 个决策、{q['optimizer_steps']} 次参数更新、{q['episodes']} 局终局，得到累计 {q['newer_coordinate']:,} 决策的新检查点。这一个更新只验证跨设备续训；不同 CUDA 栈的逐位等价另当检验。[恢复与独立检查点](raw/cross-gpu-restoration.json)"]
        elif q["admitted"]:
            lines+=["","跨设备恢复实跑未完成。原 10M 训练检查点及 CPU 侧 512 局精确重建均已保留。该额外单步试验的退出码与原始错误保存在记录中。[跨 GPU 收据](raw/cross-gpu-restoration.json) · [原始运行日志](raw/cross-gpu-restoration-run.log)"]
        else:
            lines+=["","预留的本地跨 GPU 单更新试验未在截止前获得完整空闲窗口。原检查点的原规则牌局重建及新规则的 CPU 权重迁移已经分别验证。[运行窗口](raw/cross-gpu-restoration.json)"]
    if "migration-10m-v91-qualification" in d:
        q=d["migration-10m-v91-qualification"]
        lines+=["",f"非行动者融合菜单修订后，另外以相同的真实 10M 权重完成 v9.1 迁移。{q['fresh_environment_count']} 个新局，{q['fresh_decisions']} 个新增决策、{q['new_optimizer_steps']} 次 AdamW，CPU 拆段和连续训练仍逐项相等。热启动、同版本严格续训及跨来源拒绝都有收据。[v9.1 迁移]({ 'raw/migration-10m-v91-qualification.json' }) · [可直接续训的检查点]({q['checkpoint']})"]
    if "current-batch-results" in d:
        q=d["current-batch-results"]
        lines+=["","### 最新规则的正式批量在本机能否训练","","在 RTX 3050 4 GB 上从同一份 10M 权重开新局。每组短测实际执行 512 环境 × 16 步、两轮 PPO、512 minibatch，共三次 rollout 更新。首轮预热，表中吞吐只计后两轮的 16,384 个决策和 64 次成功 AdamW。两个网络分别使用原模型投影和额外的公开场上时钟读出；全部运行在同一份 v9.1 原生引擎。[先行定义的硬件与调度](raw/current-batch-design.json) · [原始计时与检查点](raw/current-batch-results.json)","",
                "| 种子 | 读出 | 完整 PPO 决策/秒 | 峰值显存 GiB | 测量期完成局数 |","|---|---|---:|---:|---:|"]
        for z in q["details"]:
            if z["complete"]:
                label="原模型投影" if z["mode"]=="none" else "公开场上时钟"
                lines.append(f"| {z['seed']} | [{label}]({z['report']}) | {z['full_rate']:.1f} | {z['peak_bytes']/2**30:.2f} | {z['episodes']} |")
            else:lines.append(f"| {z['seed']} | [{z['mode']} 未完成](raw/{z['log']}) | — | — | — |")
        if q["paired_time_ratio"]:
            lines+=["","同一训练种子下，可见时钟网络与原投影的完整更新时间比值为 "+ "、".join(f"{v:.3f}" for v in q["paired_time_ratio"])+"。两组从空的历史对手池开局，第一次快照安排在第 64 轮，短测全部采用当前策略自博弈。原 10M 恢复阶段已有冻结对手。这里测到的吞吐须结合各自的工作负载解释。"]
    return lines
