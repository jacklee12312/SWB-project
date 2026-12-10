"""Collect matched deployment tests and exact game objectives without mixing their populations."""
import json
from pathlib import Path
from paired_progress import score_changes


def read(path):return json.loads(path.read_bytes())


def collect(lab):
    raw=lab/"raw";result={}
    from cycle_evidence import summarize as cycle_summary
    result["cycles"]=cycle_summary(raw)
    from study_extensions import collect as collect_extensions
    result["extensions"]=collect_extensions(raw)
    for name in ("sequence-endgame","discount-endgame","learned-attack-signal","discount-exposure-uniform","discount-exposure-small4m","legacy-frozen-diagnosis"):
        f=raw/(name+".json")
        if f.is_file():
            result[name]={k:v for k,v in read(f).items() if k!="cases"}|{"source":f.relative_to(lab).as_posix()}
    for stem in ("mulligan-results","mulligan-ridge","mulligan-ridge-transfer","rules64-validation","barrier-exposure-uniform","barrier-exposure-board"):
        path=raw/(stem+".json")
        if path.is_file():result[stem]=read(path)|dict(source=path.relative_to(lab).as_posix())
    result["mixed_lethals"]={p.stem.removeprefix("mixed-lethal-small-"):dict(source=p.relative_to(lab).as_posix(),summary=read(p)["summary"]) for p in sorted(raw.glob("mixed-lethal-small-*.json"))}
    result["adjacent"]=[dict(name=p.stem,source=p.relative_to(lab).as_posix(),**{k:v for k,v in read(p).items() if k in ("games","score","wins","losses","draws_or_truncations","paired_95_interval")}) for p in sorted(raw.glob("late-small-*.json")) if "score" in read(p)]
    result["mixed"]=[]
    for f in sorted(raw.glob("mixed-portal-*.json")):
        obj=read(f);result["mixed"].append({k:v for k,v in obj.items() if k!="cases"}|dict(source=f.relative_to(lab).as_posix(),name=f.stem[13:]))
    sampled={p.stem.removeprefix("deployment-"):read(p) for p in raw.glob("deployment-*.json")}
    result["deployment"]=[dict(name=n,source="raw/deployment-"+n+".json",**{k:v for k,v in row.items() if k in (
        "score","wins","losses","draws_or_truncations","games","paired_95_interval","agent_temperature","opponent_temperature")}) for n,row in sampled.items()]
    deltas=[]
    for a,b in (("small-1m-t0","small-1m-t1"),("small-10m-t0","small-10m-t1"),
                ("small-1m-t0","small-10m-t0"),("small-1m-t1","small-10m-t1")):
        if a in sampled and b in sampled:deltas.append(dict(parent=a,child=b,**score_changes(sampled[a],sampled[b])))
    result["deployment_deltas"]=deltas
    return result


def paragraphs(d):
    lines=[]
    from cycle_evidence import paragraphs as cycle_paragraphs
    lines+=cycle_paragraphs(d.get("cycles",{}))
    from study_extensions import paragraphs as extension_paragraphs
    lines+=extension_paragraphs(d["extensions"])
    rule=d.get("rules64-validation")
    if rule:
        lines+=["","### 屏障重新赋予与训练引擎的适用范围","",
            f"在原精灵对皇家牌组的 {rule['constructed_games']} 条真实行动轨迹中，露莉亚自带的屏障与米榭儿再次赋予的屏障被旧引擎累加。她连续两次受伤后均存活，且已无抵挡次数时仍显示屏障。修订后她在第一次受伤时失去屏障，第二次受到伤害并被破坏。两个安息的神殿同时给予主战者屏障也只抵挡一次。新规则版通过 {rule['rust_passed']} 项 Rust、{rule['python_passed']} 项 Python、{rule['games']:,} 局双入口与 156 卡／270 场景／732 次规则执行。已完成训练沿用各自原版本。[实际分支和原生验收]({rule['source']}) · [官方术语](https://shadowverse-wb.com/en/help/) · [多次赋予的行为](https://gamewith.net/shadowverse-wb/69078)"]
        for tag,label in (("uniform","均匀策略"),("board","固定控场")):
            r=d.get("barrier-exposure-"+tag)
            if r:
                lines.append(f"{label}的 {r['games']} 局中，旧版有 {r['old_stacked']['games']} 局重复持盾、{r['old_spent_keyword_still_displayed']['games']} 局显示已消耗的随从关键词。新版逐步复核后对应数量均为零。在相同机会与决策随机流下，{r['compared'].get('any_body_or_hp_difference',0)} 局出现战场身材、单位或主战者生命差异，{r['compared'].get('seat0_outcome_changes',0)} 局的最终胜负发生变化。[逐局对照]({r['source']})")
    if d.get("mixed_lethals"):
        lines+=["","### 正常构筑局中四步以内的混合动作斩杀","",
            "从原七副牌的正常均匀和控场局中寻找证据。每个被选局面均已穷尽四步内只攻击的线路，并验证存在一条包含其他动作的当回合取胜线路。模型只读自己的观测，允许自行选用至多八条命令。统计只覆盖实际种子和被选局面。","",
            "| 检查点 | 均匀对局中的完整斩杀 | 控场对局中的完整斩杀 | 全体 |","|---|---:|---:|---:|"]
        for key in ("1m","4m","10m"):
            if key in d["mixed_lethals"]:
                r=d["mixed_lethals"][key];s=r["summary"]
                lines.append(f"| [Small {key.upper()}]({r['source']}) | "+" | ".join(f"{s[k]['won']}/{s[k]['cases']}（{s[k]['score']:.1%}）" for k in ("uniform","board","all"))+" |")
    tree=d.get("sequence-endgame")
    if tree:
        priors=tree["indifference_prior"]
        lines+=["","### 模型在同一个不完全信息残局里学到了什么","",
            f"枚举了两个隐藏世界的 {tree['nodes']} 个实际游戏树节点和 {tree['leaves']} 个终局，并按玩家收到的披露及自己此前的选择合并信息集。两方分别有 {tree['infosets'][0]} 和 {tree['infosets'][1]} 个信息集。用序列形式线性规划求零和均衡，对偶值与双方最佳应对均通过 1e−7 复核。以胜负为目标时，打狸猫与打歌利亚的无差异先验为 0.5；按每条引擎命令折扣 0.99 时约为 {sum(priors['command'])/2:.6f}；按真正换回合折扣时仍为 0.5。这个残局的阈值移动很小。[数值与检查点](%s) · [序列形式原始论文](https://doi.org/10.1006/game.1996.0051)"%tree['source'],
            "","固定模型按温度 1 行动，令了解自己手牌的对手做精确最佳应对。表中的 p 是指定消失法术的假设先验。输入局面完全相同，部署模型并未收到实验者指定的 p。","",
            "| 检查点更新 | 首着选狸猫 | p=0.1 胜率下界 | p=0.5 | p=0.9 |","|---|---:|---:|---:|---:|"]
        for row in tree["policies"]:
            a=row["rows"]["1"];columns=[a["priors"][p]["worst_case_win"] for p in ("0.1","0.5","0.9")]
            lines.append(f"| {row['update']} | {a['root']['1']:.1%} | "+" | ".join(f"{n:.1%}" for n in columns)+" |")
        lines.append("知道先验的最优策略分别达到 90%、50%、90%。两个阶段的策略在等先验时均接近 50%，但牌组分布发生偏移时，两者的下界朝相反方向变化。")
    for tag in ("uniform","small4m"):
        row=d.get("discount-exposure-"+tag)
        if row:
            z=row["summary"]
            lines+=["",f"在{'均匀' if tag=='uniform' else 'Small 4M'}采样的 {row['games']} 场真实构筑局中，从各方首次有选择的常规行动到终局，中位数还需 {z['commands']['median']:.0f} 次命令、{z['turns']['median']:.0f} 次回合转换。给同一个终局按 γ=0.99 计，从这个时点看到的奖励系数中位数分别为 {z['terminal_command_weight']['median']:.3f} 和 {z['terminal_turn_weight']['median']:.3f}。这是沿已知轨迹的精确蒙特卡洛标签；真正的 PPO 训练另有 GAE 与价值自举。[逐局口径]({row['source']})"]
    tell=d.get("learned-attack-signal")
    if tell:
        probs=[r["tests"]["same_identity"]["1"]["probability_of_reaching_paired_decision"] for r in tell["policies"]]
        gains=[r["tests"]["same_identity"]["1"]["conditional"]["gain"] for r in tell["policies"]]
        lines+=["",f"让 1M、4M、10M 冻结策略当真实对手，自行选择两次同名随从攻击并结束回合，在该专门设计的残局里，温度 1 下这两条线路合计概率最多 {max(probs):.2g}。已经抵达两条线路之一时，再读取具体顺序，按两种后手牌的终局胜负矩阵计算，三份权重的最佳回应增益最大为 {max(gains):.1%}。真实普通对局里有同名攻击机会，不能据此给这些机会赋予假设示意中的 30 个百分点收益。[条件概率及每步选择]({tell['source']})"]
    mull=d.get("mulligan-results")
    if mull:
        lines+=["","### 单独测第一次换牌对终局的贡献","",
            f"七副牌全配对、换边和 16 个重复，共 {mull['openings']:,} 个真实四卡起手。每个起手的全部 16 个子集都由原生引擎实际走到终局，共 {mull['branch_games']:,} 局，换牌起计执行 {mull['native_decisions']:,} 条命令。后续双方统一采用同一控场规则。学习方仅能读取起手视角。低费指标是换牌完成时至少保有一张印刷费用不超过 2 的随从，用剩余牌表和无放回分布精确计算。","",
            "| 起手策略 | 平均换几张 | 获得低费随从的概率 | 后续统一控场的终局得分 | 相对全保留的成对差及 95% 区间 |","|---|---:|---:|---:|---:|"]
        for name,label in (("keep_all","全保留"),("replace_all","全换"),("board_mulligan","固定控场"),("small1m_greedy","Small 1M 最高分"),("small4m_greedy","Small 4M 最高分"),("small10m_greedy","Small 10M 最高分"),("small10m_sampled","Small 10M 采样")):
            row=mull["policies"][name];delta=mull["comparisons"].get(name+"__vs__keep_all");effect="参考点"
            if delta:
                lo,hi=delta["paired_95"];effect=f"{100*delta['delta']:+.1f} pp [{100*lo:+.1f}, {100*hi:+.1f}]"
            lines.append(f"| [{label}]({mull['source']}) | {row['mean_cards_replaced']:.2f} | {row['early_follower_after_redraw_expected']:.1%} | {row['terminal_score']:.1%} | {effect} |")
        delta=mull["comparisons"]["small10m_greedy__vs__small1m_greedy"];lo,hi=delta["paired_95"]
        lines.append(f"只替换开局的最高分决策，把 1M 换成 10M 的差值为 {100*delta['delta']:+.1f} 个百分点，区间 [{100*lo:+.1f}, {100*hi:+.1f}]。低费随从获得率的提高并未在这里转化成同等幅度的胜率提高。")
    ridge=d.get("mulligan-ridge")
    if ridge:
        comp=ridge["results"]["board"];lo,hi=comp["delta_paired_95"];ours=ridge["results"]["counterfactual_ridge"]
        lines+=["",f"另用训练集的全分支终局收益，回归每个换牌子集相对同起手各动作均值的优势。预留 {ridge['independent_openings']:,} 个全新起手、{ridge['independent_counterfactual_games']:,} 局评测，岭回归的开局策略得分 {ours['terminal_score']:.1%}，相对固定控场换牌 {100*comp['delta_ridge_minus_policy']:+.1f} 个百分点，95% 区间 [{100*lo:+.1f}, {100*hi:+.1f}]。[训练拆分、保留权重和终局检验]({ridge['source']})"]
    transfer=d.get("mulligan-ridge-transfer")
    if transfer:
        lo,hi=transfer["paired_95"]
        lines.append(f"再换一批独立开局，双方的后续策略统一为 Small 10M 取最高分对固定控场，只替换 Small 的第一次换牌选择。{transfer['openings']:,} 对开局中有 {transfer['different_opening_actions']} 对选择不同；保留 Small 换牌得分 {transfer['small_score']:.1%}，采用岭回归换牌得分 {transfer['ridge_score']:.1%}，配对差 {100*transfer['delta']:+.1f} 个百分点，95% 区间 [{100*lo:+.1f}, {100*hi:+.1f}]。[独立续局转移]({transfer['source']})")
    if d["adjacent"]:
        lines+=["","### 训练后段的相邻检查点直接交手","","各场使用相同 8 个独立机会种子组、28 种无序牌组对和两个座位。这里检验新增经验量直接带来的对手关系。","",
            "| 较晚模型对较早模型 | 胜／平或截／负 | 得分和 95% 区间 |","|---|---:|---:|"]
        for row in d["adjacent"]:
            lo,hi=row["paired_95_interval"]
            lines.append(f"| [{row['name']}]({row['source']}) | {row['wins']}/{row['draws_or_truncations']}/{row['losses']} | {row['score']:.1%} [{lo:.1%}, {hi:.1%}] |")
    if d["mixed"]:
        lines+=["","### 与持有未见构筑的固定控场对手实战","",
            "被测方使用七副熟悉牌组，对面为六种复仇者构筑比例，四个构筑与机会种子，每组换边。共用同一对手、牌表和机会，另列原两副和四种未见混合比例。","",
            "| 被测方 | 原牌表得分（局） | 未见构筑得分（局） | 未见构筑相对参考的变化和 95% 区间 |","|---|---:|---:|---:|"]
        for row in d["mixed"]:
            a,b=[row["summary"][k] for k in ("pure","novel")]
            delta="参考点"
            if "delta_95" in b:
                lo,hi=b["delta_95"];delta=f"{100*b['delta_vs_reference']:+.1f} pp [{100*lo:+.1f}, {100*hi:+.1f}]"
            lines.append(f"| [{row['name']}]({row['source']}) | {a['score']:.1%}（{a['games']}） | {b['score']:.1%}（{b['games']}） | {delta} |")
    if d["deployment_deltas"]:
        lines+=["","### 训练时采样与部署时取最高分","","固定控场对手、开局、座位和机会种子。t0 取最高分合法动作，t1 用独立随机流按策略概率采样。成对差值按牌组分层，包含同一机会上的两个座位。","",
            "| 变更 | 旧得分 | 新得分 | 差值及 95% 区间 |","|---|---:|---:|---:|"]
        for x in d["deployment_deltas"]:
            lo,hi=x["paired_95"]
            lines.append(f"| [{x['parent']} → {x['child']}](raw/deployment-{x['child']}.json) | {x['score_parent']:.1%} | {x['score_later']:.1%} | {100*x['delta']:+.1f} pp [{100*lo:+.1f}, {100*hi:+.1f}] |")
    return lines
