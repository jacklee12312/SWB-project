"""Collect native permission, signal, and checkpoint comparisons for the research report."""
import json
from pathlib import Path

from paired_progress import score_changes


def read(p):
    return json.loads(p.read_bytes())


def collect_information(lab):
    raw=lab/"raw"
    entries={}
    names=["hand61-validation","hand-bounds-v61","attack62-validation","belief-endgame-v62",
           "identical-attacker-v61","identical-attacker-v62","history-signal-v62",
           "hand-exposure-uniform","hand-exposure-small4m","projection-delta-uniform",
           "projection-delta-small4m","attack-exposure-uniform","attack-exposure-small4m",
           "history-role-readout","natural-order-uniform","natural-order-small4m","archetype-belief",
           "history-budget-uniform","history-budget-small4m","belief-qualification","archetype-shift","hand-forecast",
           "cost63-validation","cost-exposure-uniform","cost-exposure-small4m","residual-hand-forecast"]
    for name in names:
        p=raw/(name+".json")
        if p.is_file():
            entries[name]={k:v for k,v in read(p).items() if k not in ("cases","worlds","certificate","examples","by_episode")}
            entries[name]["source"]=p.relative_to(lab).as_posix()

    expanded=raw/"residual-hand-forecast-with-small.json"
    if expanded.exists():
        entries["residual-hand-forecast"]=read(expanded)|dict(source=expanded.relative_to(lab).as_posix())

    def standard(arena):
        return dict(cases=[dict(deck_a=r["i"],deck_b=r["j"],agent_seat=r["seat"],seed=r["seed"],score=r["score"])
                           for r in arena["cases"]],opponent_sha256=arena["opponent_source"],score=arena["score"])
    arenas=[];deltas=[]
    for p in sorted(raw.glob("public61-arena-*.json")):
        current=read(p)
        name=p.stem.removeprefix("public61-arena-")
        historic=raw/("public-arena-"+name+".json")
        old=read(historic) if historic.exists() else None
        def scores(a):
            return {(r["i"],r["j"],r["seed"],r["seat"]):r["score"] for r in a["cases"]}
        agreement=None
        if old:
            x,y=scores(old),scores(current);assert x.keys()==y.keys()
            agreement=sum(x[k]==y[k] for k in x)
        arenas.append({k:v for k,v in current.items() if k!="cases"}|
                      dict(name=name,source=p.relative_to(lab).as_posix(),equal_scores_with_old=agreement))
        if name.endswith("-1m") or name=="board":continue
        parent=raw/("public61-arena-"+name.split("-")[0]+"-1m.json")
        if parent.exists():
            delta=score_changes(standard(read(parent)),standard(current))
            deltas.append(dict(name=name,source=p.relative_to(lab).as_posix(),parent=parent.relative_to(lab).as_posix(),**delta))
    entries["corrected_arenas"]=arenas
    entries["corrected_deltas"]=deltas
    failed=raw/"swb-research-1209-163811"
    if (failed/"finish.json").exists():
        log=failed/"results/memory-masked/updates.jsonl"
        rows=[json.loads(s) for s in log.read_text().splitlines() if s.strip().endswith("}")]
        cps=sorted(log.parent.glob("update-*.pt"))
        entries["incomplete_memory_study"]=dict(code=read(failed/"finish.json")["code"],logged_updates=rows[-1]["update"],
            logged_steps=sum(s["decisions"] for s in rows),checkpoint=cps[-1].name if cps else None,
            source=log.relative_to(lab).as_posix())
    return entries


def information_paragraphs(entries):
    lines=[]
    h=entries.get("hand61-validation");b=entries.get("hand-bounds-v61")
    if h and b:
        lines+=["","### 谁知道对手手里还有什么","",
            f"修正前，秘密融合一张不同的素材就足以改变对手看到的剩余妖精数。两副合法 40 卡牌组实战生成八对轨迹，修正前八对全部可区分，v6.1 八对全部具有相同的对手审计与输入。两条轨迹都保证手里至少有一张妖精。另在 {b['counts']['games']} 局抽查双方手牌 {b['counts']['observer_hands']:,} 次，对照实际私有手牌，{b['counts']['guaranteed_cards']:,} 张有保证的卡均存在。普通融合按隐藏手牌槽位处理；官方客户端牌背动画的可追踪程度仍待实机核查。[八对合法开局](raw/fusion-constructed-v61.json) · [双入口及卡牌回归]({h['source']}) · [独立手牌核查]({b['source']})"]
    for tag in ("uniform","small4m"):
        a=entries.get("hand-exposure-"+tag);d=entries.get("projection-delta-"+tag)
        if a and d:
            lines+=["",f"{'均匀合法行动' if tag=='uniform' else '按 Small 4M 行动分布采样'}的 {a['games']} 局中，共有 {d['decisions']:,} 个决策；敌方保证手牌字段在 {a['counts'].get('different',0)} 个决策发生变化，整个输入在 {d['changed_inputs']} 个决策发生变化。把同一个 Small 4M 的权重分别作用在两种输入上，最高分合法动作变化 {d['changed_greedy_actions']} 次。双方实际执行相同动作，沿途决策者、合法掩码、奖励和结束标志均一致。此处衡量覆盖频率及单步响应，未估算胜率影响。[逐局手牌]({a['source']}) · [完整输入与策略]({d['source']})"]
    q=entries.get("belief-endgame-v62");a=entries.get("attack62-validation")
    if q and a:
        lines+=["","### 玩家无法知道的牌，与玩家可以记住的攻击","",
            "在原生引擎中构造两个残局。对手领袖只剩 1 点生命，暗手是可以指定目标消失的「颓废之泪」，或可以打全场 3 点的「圣辉闪烁」。玩家全部披露、模型输入、合法动作相同，却应分别打出潜行的「熟虑的狸猫」或能扛住三点的「激震的歌利亚」。下表逐项搜索至真正胜负；一套双方世界通用的玩家后续策略达到每项上界。[局面、行动和终局见证]("+q['source']+")","",
            "| 首着 | 指定消失 | 全场三点 |","|---|---:|---:|","| 结束回合 | 0 | 0 |","| 熟虑的狸猫 | 1 | 0 |","| 激震的歌利亚 | 0 | 1 |","",
            "令 p 为在当前信息集下对指定消失的信念。可实现胜率为 max(p, 1−p)，能偷看暗牌时为 1。等先验时，两者相差整整 50 个百分点。胜率标签可以使用训练时真实终局，部署时的价值估计须对可能的暗牌取条件期望。",
            f"第二组残局给对手两个同名、同身材的随从。它们以左后右或右后左各攻击一次，产生同一最终场面和合法动作。旧 v6.1 的全部 2,988 字节也相同；v6.2 在既有事件的两个保留字节写入攻击当时的来源和目标槽位，本例只在偏移 {a['source_slot_offsets']} 出现差异。相同顺序下，改变对手暗牌仍对玩家完全不可见。以各半先验、对手按暗牌以 80% 概率使用约定顺序为例，记住顺序能达到 80% 胜率，忽略则最多 50%。相关性是实验指定的对手策略；真实自博弈的相关性有待测量。[旧输入](raw/identical-attacker-v61.json) · [新输入及终局](raw/identical-attacker-v62.json)",
            f"v6.2 通过 Rust {a['rust_passed']} 项、Python {a['python_passed']} 项，以及第 9、10 弹 156 张、270 个场景、732 次执行。两个入口比对 {a['games']:,} 局、{a['decisions']:,} 个决策；{a['privacy_pairs']:,} 个隐藏世界配对通过，八对普通融合保持一致。Small 长训所用引擎、公开死亡等预登记对照的引擎与该修订分别归档。[原生验收]({a['source']}) · [版本包](engine/pov-v62/README.md)"]
    for tag in ("uniform","small4m"):
        x=entries.get("attack-exposure-"+tag);twins=entries.get("natural-order-"+tag)
        if x:
            c=x["counts"];ret=x["retention"]
            lines+=["",f"在{'均匀采样' if tag=='uniform' else 'Small 4M 采样'}的 {c['games']} 局中，{c['attacks']:,} 次攻击中有 {c['ambiguous_attacks']:,} 次可以用同名的另一张牌合法地完成相同来源或目标的攻击，覆盖 {c['games_with_ambiguous_attack']} 局。其中 {ret['any_to_choice']:,} 次等到了对手下一次有多个动作的决策。最近 24 个事件保留 {ret['any_in_H24']:,} 次，最近 16 个事件加最近四次敌方攻击保留 {ret['any_in_H16_plus_4_enemy_attacks']:,} 次。此处只评价对攻击的记忆。[各字段和窗口]({x['source']})"]
        if twins:
            c=twins["counts"]
            lines.append(f"沿同批真实开局交换两次同名攻击，有 {c['slot_only_twins']} 对在交换后仅公开槽位不同。继续执行相同动作，在至多 {twins['continuation_cap']} 个决策内，{c['first_equal_full32']} 对到达了对手有多个合法动作、完整历史仍不同、但全部 2,988 字节和合法掩码完全相同的局面，分布在 {twins['games_with_full32_collision']} 局。母局均为普通七副牌，此处未测顺序上的胜率差。[可执行前缀]({twins['source']})")
    roles=entries.get("history-role-readout")
    if roles:
        x=roles["tests"]["source"];y=roles["tests"]["target"];fit=y["directed_least_squares"]["directed_both"]
        lines+=["",f"对 {x['pairs']} 对仅来源顺序不同、{y['pairs']} 对仅目标顺序不同的局面，Small 4M 的 H24 对来源可以产生数值差，对目标顺序的策略总变差和价值差最大均为 {y['frozen_network']['H24']['max_policy_tv']:.1g}。原因可定位至历史投影读取第 10 号字节，遗漏第 11 号字节。显式区分来源和目标的线性监督读出在留出目标顺序样本上恢复 {fit['heldout_correct']}/{fit['heldout_n']}；这项标签衡量顺序的可恢复性。[冻结权重与读出]({roles['source']})"]
    for tag in ("uniform","small4m"):
        b=entries.get("history-budget-"+tag)
        if b:
            h=b["summary"]["H24"];a=b["summary"]["H16_A4_P4"]
            lines+=["",f"在同一批{'均匀' if tag=='uniform' else 'Small 4M'}轨迹上，同时统计两次己方可选择行动之间的敌方攻击、出牌、召唤、死亡等 14 类事件。24 个普通事件位保留其总数的 {h['micro']:.1%}；16 个普通位加四次敌方攻击及四次出牌保留 {a['micro']:.1%}。其中攻击保留率由 {h['by_kind']['attack']['rate']:.1%} 增至 {a['by_kind']['attack']['rate']:.1%}，召唤由 {h['by_kind']['summon']['rate']:.1%} 降至 {a['by_kind']['summon']['rate']:.1%}。两种分配都使用 24 个位置。不同类型事件对策略胜率的权重仍待估计。[分类型的分母与计数]({b['source']})"]
    arche=entries.get("archetype-belief")
    if arche:
        lines+=["","### 真实牌表下的公开信念预测","",
            "复仇者的莉洁纳、米乌两副训练构筑有 8 种共同初始身份，另有 15 种各自独有。每种行为用相同己方牌组、座位、种子生成 560 对开局，每对隐藏牌表各取一副。两种行为合计 2,240 局，所有成对开局的玩家披露和原生输入均相等。下表只计每次对手完成第 1 至 4 回合后、两种牌表都出现的己方可选决策。训练和留出机会种子完全分离。对数损失用自然对数，越小越好；固定各半先验为 0.693。手牌预测只统计尚未确认的身份。[成对采样](archetype_samples.py) · [读出权重的拟合和拆分](archetype_belief.py)","",
            "| 拟合行为 → 留出行为 | 样本 | 当前公开局面 | 加最近 24 条内的出牌 | 加整局公开出牌 | 冻结 Small 全局读出 | 牌表正确率（整局） | 未知手牌损失，先验 → 公开信念 |","|---|---:|---:|---:|---:|---:|---:|---:|"]
        for name,x in arche["experiments"].items():
            curr=x["current"]["archetype"];hist=x["all_public_plays"]["archetype"];recent=x["recent24"]["archetype"];base=x["frozen_small"]["archetype"]
            hand=x["all_public_plays"]["unconfirmed_hand"]["log_loss"];prior=x["prior"]["unconfirmed_hand"]["log_loss"]
            pretty=name.replace("_to_"," → ").replace("uniform","均匀").replace("board","控场")
            lines.append(f"| [{pretty}]({arche['source']}) | {curr['n']:,} | {curr['log_loss']:.3f} | {recent['log_loss']:.3f} | {hist['log_loss']:.3f} | {base['log_loss']:.3f} | {hist['accuracy']:.1%} | {prior:.3f} → {hand:.3f} |")
        lines+=["","原始记录保留每个对手回合的得分、校准、共同机会种子上的损失差区间。固定开局先验、两副候选构筑、两种行为和有限训练样本限定了解释范围。该实验验证了手牌预测价值，策略收益由独立 PPO 对照检验。"]
    shifted=entries.get("archetype-shift");forecast=entries.get("hand-forecast")
    if shifted and forecast:
        lines+=["","### 对手带一副从未见过的构筑时","","两副复仇者牌组固定相同的 17 张，在另外 23 张中改变来源。每种行为生成 336 个五路配对开局、1,680 局，涵盖 1,008 副不同的混合牌表。双方牌表只影响引擎发牌和监督标签。若混入 12/23 张异来源牌，拘泥于两副纯牌表的推断会损害手牌预测。"]
        for behavior,title in (("uniform","均匀"),("board","控场")):
            row=shifted["trials"][behavior]["results"][2]
            lines.append(f"{title}行为下，未确认手牌的平均对数损失从各半先验的 {row['uncertain_hand_loss_equal']:.3f} 增至 {row['uncertain_hand_loss_public_fit']:.3f}。两种牌表各自独有的牌都已打出的 {row['both_deck_signatures_played']} 个观察时点中，模型仍有 {row['high_confidence_despite_both']} 次给某一纯牌表至少 90% 的概率。[逐比例复核]({shifted['source']})")
        lines+=["","保持每种行为的训练对局预算为 840，各用 1,680 局新机会评测。训练中的混合计数为 6、12、17 张；下表只计测试中从未出现过的 3、9、14、20 张四种比例。直接模型预测 15 个未确认身份的在手概率。表内对数损失越低越好，区间按配对机会种子重采样。","",
            "| 训练 → 测试行为 | 两副纯牌表推断 | 混合牌表推断 | 混合训练直接预测手牌 | 混合推断减纯牌表的 95% 区间 |","|---|---:|---:|---:|---:|"]
        for name,row in forecast["evaluations"].items():
            s=row["unseen_hybrid_ratios"]["scores"];delta=s["mixed_posterior"]["delta_95"]
            lbl=name.replace("_to_"," → ").replace("uniform","均匀").replace("board","控场")
            lines.append(f"| [{lbl}]({forecast['source']}) | {s['pure_posterior']['log_loss']:.3f} | {s['mixed_posterior']['log_loss']:.3f} | {s['mixed_direct']['log_loss']:.3f} | [{delta[0]:+.3f}, {delta[1]:+.3f}] |")
        lines+=["","这改变了训练路线。牌表分类头适合已知比赛阵容，开放匹配应优先检验对未确认手牌组成的直接预测，并单独评测未见构筑上的策略胜率。"]
    residual=entries.get("residual-hand-forecast")
    if residual:
        lines+=["","### 从两副牌推广到全部七副牌的未知手牌","",
            "设真实手牌多重集为 N，玩家可以保证的身份下界为 L，未知槽数为 m。监督目标是 N−L 的身份计数，预测输出为 L+m·softmax(z)。这样每次预测的期望手牌总数都等于公开手牌数，已知一张牌时仍允许暗手存在同名副本。为七副牌的 98 种初始身份各设一项，其余衍生身份按其他牌合计。估计的是各身份的条件期望数量，牌与牌之间的联合相关性尚待刻画。",
            "均匀和控场各跑 980 场正常构筑局。同一场的双方及各回合只属于同一数据折。每种行为用 735 局拟合、245 局留出；Small 轨迹如列出，只用于外部测试。每个未知牌槽采用身份对数损失，越小越好。所有输入来自观察者可见数据。","",
            "| 拟合 → 评测 | 决策样本 | 未知牌槽 | 职业先验 | 基础状态 | 加公开区域 | 加最近出牌 | 加整局出牌 | 整局减最近的 95% 区间 |","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name,row in residual["results"].items():
            scores=row["scores"];vals=[scores[k]["log_loss_per_unknown_slot"] for k in ("class_prior","basic","current","recent","history")]
            lo,hi=scores["history"]["interval_vs_recent"]
            tag=name.replace("_to_"," → ").replace("uniform","均匀").replace("board","控场").replace("small4m","Small 4M")
            lines.append(f"| [{tag}]({residual['source']}) | {row['rows']:,} | {row['unknown_slots']:,} | "+" | ".join(f"{n:.3f}" for n in vals)+f" | [{lo:+.4f}, {hi:+.4f}] |")
        lines+=["","两种同分布评测均支持读取当前公开区域；进一步增加整局公开出牌的增益区间均跨零。在控场训练、均匀评测的行为偏移下，长历史还会恶化这个读出。特定职业的牌表推断结果与全部职业的未知牌槽指标覆盖不同的决策和标签。"]
    cost=entries.get("cost63-validation")
    if cost:
        lines+=["","### 同为零费的手牌，回合结束后要花多少费用","",
            f"两份真实规则残局中，「梅格的挚友·玛丽亲」因己方 3 费随从超进化而被临时设为零费。v6.2 的 2,988 字节、合法动作及对手视角都相同。依次结束两个回合并花净 10 PP，一条路线还能打出玛丽亲，另一条已经不能。v6.3 复用己方手牌的两个保留字节，投影现有效果在当前回合结束后、仅保留永久效果时的费用。此局仅字节 {cost['differing_offsets']} 不同，对手所有观测保持一致。另用合法龙族构筑正常出牌，四局「龙骑突击」产生永久减费，四局「绚丽凤凰·小凤」让牌堆费用减半；两个入口逐步一致。前一项是隔离反例，后一项证明两种费用都能从合法牌组产生。[隔离反例](raw/cost-horizon-v63.json) · [八局实战](raw/cost-constructed-v63.json)",
            f"v6.3 通过 Rust {cost['rust_passed']} 项、Python {cost['python_passed']} 项，覆盖原 156 张、270 场景、732 次执行。两个入口在 {cost['games']:,} 局、{cost['decisions']:,} 个决策一致，{cost['hidden_pairs']:,} 对隐藏世界通过。训练用的冻结版本维持原协议。[验收记录]({cost['source']}) · [补丁](engine/pov-v63/README.md)"]
        for tag in ("uniform","small4m"):
            row=entries.get("cost-exposure-"+tag)
            if row:
                n=row["counts"]
                lines.append(f"七副牌{'均匀采样' if tag=='uniform' else 'Small 4M 采样'}的 {row['games']} 局、{n['decisions']:,} 个决策中，{n['with_temporary_cost']} 个包含临时费用修正，{n['with_changed_projection']} 个需要写入不同的到期费用。该反例的规则价值与原牌组中的暴露频率应分别判断。[频率]({row['source']})")
    failed=entries.get("incomplete_memory_study")
    if failed:
        lines+=["",f"公开死亡记忆的早期配对实验在屏蔽组第 {failed['logged_updates']} 次更新后中断，已记录 {failed['logged_steps']:,} 个决策，最新已传回检查点为 {failed['checkpoint']}。该次实验没有完成另一组，两组差值不可估计。后来获准使用修正后的 AMP 和同一 v6.1 引擎，从新初始化按预登记方案重做整对实验。[失败组日志]({failed['source']}) · [重做准入](memory_recovery_study.py)"]
    if entries["corrected_arenas"]:
        lines+=["","### 修正手牌视角后重测同一搜索对手","","| 被测方 | 胜／平／负 | 得分和 95% 区间 | 与旧引擎同分的对局 |","|---|---:|---:|---:|"]
        for r in entries["corrected_arenas"]:
            lo,hi=r["paired_95"];agree="待配对" if r["equal_scores_with_old"] is None else f"{r['equal_scores_with_old']}/{r['games']}"
            lines.append(f"| [{r['name']}]({r['source']}) | {r['wins']}/{r['draws']}/{r['losses']} | {r['score']:.1%} [{lo:.1%}, {hi:.1%}] | {agree} |")
        for r in entries["corrected_deltas"]:
            lo,hi=r["paired_95"]
            lines.append(f"相对同模型的 1M 检查点，{r['name']} 在同一批开局的搜索对手得分变化 {100*r['delta']:+.1f} 个百分点，按牌组分层、机会种子聚类的 95% 区间为 [{100*lo:+.1f}, {100*hi:+.1f}]。此区间只覆盖评测种子。[逐场记录]({r['source']})")
    return lines
