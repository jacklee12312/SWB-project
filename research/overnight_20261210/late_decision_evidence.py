"""Summarize causal public-clock tests, expanded hidden-order checks and follow-up policy fits."""
import json


def collect(raw):
    def read(name):
        return json.loads((raw/(name+".json")).read_bytes())
    out={}
    from disclosure_evidence import collect as collect_disclosures
    out["disclosures"]=collect_disclosures(raw)
    for tag in ("topdeck-full-tail","public-clock-decision","public-clock-all-actions","public-clock-out-of-sample",
                "tactical-residual-diagnosis","continuation-readout-evaluation","continuation-horizon-control",
                "continuation-confirm-fresh","continuation-confirm-sampled","board-clock-learned-decisions",
                "board-clock-policy-qualification","board-clock-transfer","board-clock-ppo-profile"):
        path=raw/(tag+".json")
        if path.is_file():
            data=read(tag);out[tag]={k:v for k,v in data.items() if k not in ("cases","rows","data","fit_tapes","setups","disagreements","decisions","geometry")}
            if tag=="public-clock-out-of-sample":
                out[tag]["unseen_fallbacks"]=sum(c["fallback_moves"] for row in data["data"] for p in row["policies"].values() for c in p["heldout"])
    out["continuation"]={s:read("continuation-"+s)["stats"] for s in ("train","development","heldout")
                         if (raw/("continuation-"+s+".json")).is_file()}
    out["fresh_seed_board"]={s:read(f"seed-replica-{s}-board-change") for s in (647,983)
                             if (raw/f"seed-replica-{s}-board-change.json").is_file()}
    return out


def section(d):
    from disclosure_evidence import section as disclosure_section
    out=disclosure_section(d.get("disclosures",{}))
    if "topdeck-full-tail" in d:
        q=d["topdeck-full-tail"]
        out+=["","### 将整段余序纳入信息集","",
              f"对米乌的同一局面，在 {q['physical_cards']} 张余牌中，有 {q['movable_physical_cards']} 张能通过原始牌表交换，逐一确定其原始物理槽。其余一张保持原位。每种可摸身份另取 {q['sampled_per_identity']} 种完整余序，共 {q['worlds']} 种。每种都从正常开局重放，两位玩家各自的完整披露、决定方的合法掩码以及实际选择命令的含义在 {q['compared_both_viewer_boundaries_each']} 个边界一致。根局面除己方牌序以外的完整引擎指纹相同，含对手暗手和未来随机流。","",
              f"按可移动牌的张数加权，包含结束回合的四步搜索给原定序列、只看本方信息的最优策略、看透全部真实世界的上界分别为 {q['fixed']}/{q['prior_mass']}、{q['visible_best']}/{q['prior_mass']}、{q['oracle_best']}/{q['prior_mass']}，均等于 2/17。上一组对 18 张全库存按身份加权，结果为 2/18。两次定义的抽样总体不同，在两者中都只有下一张为斯卡雷特时能赢。正常实战中的后验仍取决于此前换牌和检索等条件。[原始牌表排列、真实抽序及逐首着结果](raw/topdeck-full-tail.json)"]
    if "public-clock-decision" in d:
        q=d["public-clock-decision"];total=q["outcomes_per_cell"];v=q["totals"]
        out+=["","### 公开记忆能改变的终局决策","",
              "在复仇者的导入残局里，巴别隆城可能将在回合结束时打掉敌方最后 2 血，也可能只回复己方。另一条合法路线用奏绝的独唱献祭这座城，随机打一个敌方随从。若守护被击破，己方可打脸取胜；若没有斩杀，敌方下一步可合法打脸结束游戏。两种城的阶段都从真实入场、策动、倒数和回合结算产生。双方场位、法术和身体数值都在记录里。","",
              f"交换敌方守护左右位置，在同一批未来随机流实际执行到 {q['terminal_rollouts']:,} 个终局。第三段待发时结束回合赢 {v['third_end']}/{total}，献祭赢 {v['third_sacrifice']}/{total}。第二段待发时两者分别赢 {v['second_end']}/{total} 和 {v['second_sacrifice']}/{total}。两种阶段等概率、两种打法中择一，旧投影可得 {q['v7_best_over_two_plans']:.0%}，知道公开阶段可得 {q['v8_best_over_two_plans']:.0%}。[四组真实终局](raw/public-clock-decision.json) · [巴别隆城](https://shadowverse-wb.com/en/deck/cardslist/card/?card_id=10703210) · [奏绝的独唱](https://shadowverse-wb.com/en/deck/cardslist/card/?card_id=90074310)"]
    if "public-clock-out-of-sample" in d:
        q=d["public-clock-out-of-sample"];s=q["scores"];lo,hi=q["paired_chance_95"]
        out+=["",f"再让己方合法花完 9 PP，在 1 PP 的同输入局面穷举四步内所有合法首着与续着，包括结束回合。由 64 条未来随机流拟定每个观察条件下的行动，在全新 1,024 条随机流冻结执行，每种输入实际评测 {q['trials_per_policy']:,} 次。本回合内真实斩杀率 v7 为 {s['v7']:.2%}，v8 为 {s['v8']:.2%}，差 {100*q['heldout_gain']:+.2f} 个百分点，按共同未来随机流配对的 95% 区间 {100*lo:.2f} 至 {100*hi:.2f}。两种策略遇到训练树之外输入后调用后备动作共 {q['unseen_fallbacks']} 次。这衡量指定残局中公开记忆的决策价值。游戏分布里的出现率及 PPO 增益另行衡量。[全合法搜索](raw/public-clock-all-actions.json) · [冻结后新随机流验收](raw/public-clock-out-of-sample.json)"]
    if "board-clock-learned-decisions" in d:
        q=d["board-clock-learned-decisions"];y=q["summary"]["won"];t=q["summary"]["two_plan_win"];u=q["summary"]["own_turn_unresolved"];lo,hi=y["paired_geometry_95"]
        out+=["","### 公开时钟进入实际神经策略","",
              f"冻结 10M 主干，使用 48 对训练、16 对开发与 48 对独立检验的残局布置。各分割的攻击者与非守护敌方随从牌号分开，交换守护位置，并变化生命、身材和回合。双方各训练 {q['training']['visible']['parameters']:,} 个参数；两臂都能读当前公开在场卡的已有表示，只有可见臂还读场位的公开年龄、时钟阶段和溢出标记。每一次己方决策只看玩家输入。","",
              "| 验收项目 | 未适配父模型 | 屏蔽时钟 | 可见时钟 |","|---|---:|---:|---:|"]
        for label,r in (("四命令内自由行动，实际斩杀",y),("只在两条预定方案中选一，实际取胜",t),("四命令后仍在己方回合",u)):
            out.append("| "+label+" | "+" | ".join(f"{r['counts'][k]}/{r['games']}" for k in ("parent","masked","visible"))+" |")
        out+=["",f"自由行动的斩杀率提高 {100*y['visible_minus_masked']:.2f} 个百分点（按配对布置重抽的 95% 区间 {100*lo:.2f} 至 {100*hi:.2f}）。第三段可见臂全部直接完成；第二段中仍有可赢的随机命中后没有完成后续攻击，且未在四步内结束的不计胜。此处只计算导入残局上的回报。[预登记](raw/board-clock-readout-design.json) · [逐着轨迹与留出结果](raw/board-clock-learned-decisions.json)"]
    if "board-clock-policy-qualification" in d:
        out+=["","可见和屏蔽两种训练方式都从 10M 加载，经完整三次 PPO 更新与断点 1+2 次更新逐张量对比。模型、优化器、历史对手池、随机状态和游戏状态一致，冻结评估能读取 3,172 字节。[训练与续跑校验](raw/board-clock-policy-qualification.json)"]
    if "board-clock-transfer" in d:
        out+=["","换成普通七套牌，自然开局与固定控场对手每个策略各打 448 局。第三种部署只在自己的公开场上有注册时钟卡时应用可见读出。","",
              "| 部署方式 | 父模型 | 学到的策略 | 成对得分差及 95% 区间（百分点） |","|---|---:|---:|---:|"]
        for k,z in d["board-clock-transfer"]["changes"].items():
            lo,hi=z["paired_95"];name={"masked":"屏蔽时钟","visible":"可见时钟","visible-gated":"场上有注册卡时启用"}[k]
            out.append(f"| [{name}](raw/board-clock-arena-{k}.json) | {z['score_parent']:.1%} | {z['score_later']:.1%} | {100*z['delta']:+.2f}（{100*lo:+.2f} 至 {100*hi:+.2f}） |")
    if "board-clock-ppo-profile" in d and d["board-clock-ppo-profile"].get("complete_pairs",0)>0:
        q=d["board-clock-ppo-profile"]
        out+=["",f"本地 RTX 3050 在原先两项训练完成后，以同一起始权重、FP16、64 个并行环境、8 步 horizon 做了 {q['complete_pairs']} 组成对的完整 PPO 短测。v8 与 v4b 的每次更新墙钟之比中位数为 {q['median_ratio']:.3f}；每组记录实际 Adam 次数与显存。T4 的 985.6 决策/秒属于原 10M 主线。[逐对本机实测](raw/board-clock-ppo-profile.json)"]
    if "tactical-residual-diagnosis" in d:
        q=d["tactical-residual-diagnosis"]["heldout_supervision_proxy"]
        out+=["",f"第一次战术读出在 {q['parent']['roots']} 个有稳定正例的留出根上，分给已证首着的平均概率由 {q['parent']['mean_mass_on_stable']:.4f} 升到 {q['overlay']['mean_mass_on_stable']:.4f}，选最高分落入这些首着的次数均为 {q['parent']['greedy_one_of_stable']}。逐步检查四个退步例，两个分叉后的新首着仍有致胜续着，另两个新首着在四步内已无胜路。[首个分叉重新搜索](raw/tactical-residual-diagnosis.json)"]
    if "continuation-readout-evaluation" in d:
        q=d["continuation-readout-evaluation"];test=d["continuation"]["heldout"];summary=q["summary"]
        out+=["","### 首着之后，冻结模型能否实际完成斩杀","",
              "用新的 1,568 个训练、392 个开发和 784 个检验开局，从均匀与控场两种轨迹各取每局第一个混合斩杀机会。分别获得 500、119、254 个根。每个合法首着一边搜索四步内是否存在赢法，另一边强制执行该着，再让冻结的 10M 走最多七个命令。两种监督都只训练同一个 256 参数候选评分层。开发集选轮数，留出集只验收。","",
              f"留出 {test['roots']} 个真实局面中，父模型赢 {test['nominal_parent_wins']} 个。全知地为每局挑完第一步就交回父模型，最高可以赢 {test['one_move_ceiling']} 个；即有 {test['recoverable']} 个失误可只改第一步修复，还有 {test['no_one_move_recovery']} 个即使首着最优也无法靠父模型续着完成。[逐首着、逐分支实测](raw/continuation-heldout.json)","",
              "| 留出组 | 根数 | 父模型 | 学四步赢路 | 学冻结模型续着 |","|---|---:|---:|---:|---:|"]
        for key,name in (("all","全部"),("parent_fails_but_one_move_recovers","仅计父模型失败但可改首着"),("parent_already_wins","仅计父模型原本成功")):
            r=summary[key];w=r["wins"];out.append(f"| {name} | {r['roots']} | {w['parent']} | {w['existence']} | {w['continuation']} |")
        z=summary["all"]["deltas"]["continuation_minus_parent"];lo,hi=z["paired_game_95"]
        out+=["",f"学冻结续着比父模型多赢 {summary['all']['wins']['continuation']-summary['all']['wins']['parent']} 个，差 {100*z['delta']:+.2f} 个百分点（95% 区间 {100*lo:+.2f} 至 {100*hi:+.2f}）。两种读出在总分上并列；四步存在性与八步实际续着的监督时限也有差异。保留原 10M 作为部署基线。[预登记](raw/continuation-study-design.json) · [独立检验](raw/continuation-readout-evaluation.json)"]
    if "continuation-horizon-control" in d:
        s=d["continuation-horizon-control"]["summary"]
        out+=["",f"在同一验证集将两种教师的时限都设为四步，旧行为数据的八步标签和存在性读出的每个权重均复现。固定续着四步的读出在四步及八步验收分别赢 {s['4']['wins']['actual_four']}/{s['4']['roots']}、{s['8']['wins']['actual_four']}/{s['8']['roots']}；父模型分别赢 {s['4']['wins']['parent']}、{s['8']['wins']['parent']}。这是复用检验集的探索分析。为避免按这些结果反复选模型，冻结全部读出后再抽下面的独立局面。[同预算、同时限](raw/continuation-horizon-control.json)"]
    for tag,label in (("fresh","1,568 个全新均匀与固定控场开局"),("sampled","两批共 784 个冻结 4M／10M 采样自博弈开局")):
        if "continuation-confirm-"+tag not in d:continue
        q=d["continuation-confirm-"+tag]["summary"]["all"]["8"];w=q["wins"];z=q["deltas"]["actual_four_minus_parent"];lo,hi=z["paired_95"]
        out+=["",f"{label}中找到 {q['roots']} 个混合斩杀。父模型、四步存在性、八步冻结续着、四步冻结续着四者依次完成 {w['parent']}、{w['existence']}、{w['continuation']}、{w['actual_four']} 个。预先固定的四步续着头相对父模型的八步完成率差 {100*z['change']:+.2f} 个百分点，95% 区间 {100*lo:+.2f} 至 {100*hi:+.2f}。[独立机会和每个首着](raw/continuation-confirm-{tag}.json)"]
    for seed,z in d["fresh_seed_board"].items():
        lo,hi=z["paired_95"];out+=["",f"独立随机初始化 {seed} 的早期训练对固定控场对手从 {z['score_parent']:.1%} 到 {z['score_later']:.1%}，{z['games']} 局同机会配对得分差 {100*z['delta']:+.1f} 个百分点（{100*lo:+.1f} 至 {100*hi:+.1f}）。[逐局配对](raw/seed-replica-{seed}-board-change.json)"]
    return out
