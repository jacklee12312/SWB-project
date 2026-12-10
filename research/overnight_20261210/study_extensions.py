"""Results that combine actual terminal games, counterfactual private worlds and matched PPO."""
import json
from collections import Counter
from pathlib import Path
import numpy as np


def read(p):return json.loads(p.read_bytes())


def mixed_uncertainty(raw):
    paths=[raw/f"mixed-lethal-small-{m}.json" for m in ("1m","4m","10m")]
    if not all(p.is_file() for p in paths):return {}
    data=[read(p)["cases"] for p in paths]
    key=lambda r:(r["behavior"],r["own"],r["opponent"],r["seed"],r["actor"])
    assert [key(r) for r in data[0]]==[key(r) for r in data[1]]==[key(r) for r in data[2]]
    banks={}
    for behavior in ("uniform","board"):
        for r in read(raw/f"mixed-lethal-bank-{behavior}.json")["cases"]:
            banks[(behavior,r["own"],r["opponent"],r["seed"],r["actor"])]=r["trial"]
    tab=np.zeros((49,8,4));results={}
    for a,b,c in zip(*data):
        trial=banks[key(a)];assert 0<=trial<8
        tab[a["own"]*7+a["opponent"],trial]+=[1,a["won"],b["won"],c["won"]]
    rng=np.random.default_rng(3021019);repeats=rng.integers(0,8,size=(4000,49,8))
    block=tab[np.arange(49)[None,:,None],repeats].sum((1,2));total=tab.sum((0,1))
    for older,newer,title in ((1,2,"4m_minus_1m"),(2,3,"10m_minus_4m"),(1,3,"10m_minus_1m")):
        draws=(block[:,newer]-block[:,older])/block[:,0]
        results[title]=dict(delta=(total[newer]-total[older])/total[0],paired_95=np.quantile(draws,[.025,.975]).tolist())
    return results


def collect(raw):
    data={"mixed_changes":mixed_uncertainty(raw)}
    from artifact_evidence import evidence
    data["artifacts"]=evidence(raw)
    from public_history_evidence import collect as public_history
    data["public_history"]=public_history(raw)
    from learning_followup_evidence import collect as followup
    data["learning_followup"]=followup(raw)
    for tag in ("hand-comparison","comparison-memory"):
        p=raw/(tag+".json")
        if p.is_file():
            src=read(p)
            if tag=="hand-comparison":src["normal"].pop("cases",None)
            data[tag]=dict(**src,raw="raw/"+p.name)
    for tag in ("fusion-ppo-design","clock-study-design","clock-study-admission","clock-qualification","clock-value-paired"):
        f=raw/(tag+".json")
        if f.is_file():data[tag]=dict(payload=read(f),raw="raw/"+f.name)
    runs={}
    for p in [*sorted(raw.glob("fusion-ppo-*-*/summary.json")),*sorted(raw.glob("clock-ppo-*/summary.json"))]:
        logs=p.parent/"updates.jsonl";meta=read(p.parent/"run.json")
        rows=[json.loads(s) for s in logs.read_text().splitlines() if s.strip()]
        counters=Counter()
        for row in rows:counters.update(row.get("fusion_workflow",{}))
        runs[p.parent.name]=dict(decisions=sum(r["decisions"] for r in rows),episodes=sum(r["episodes"] for r in rows),
            truncations=sum(r["zero_reward_ends"] for r in rows),fusion=dict(counters),rate=read(p)["full_ppo_decisions_per_s"],
            source="raw/"+p.parent.name+"/summary.json",parent=meta["spec"].get("weights_only_parent"))
    data["runs"]=runs
    arenas={}
    for p in [*sorted(raw.glob("fusion-ppo-*-*.json")),*sorted(raw.glob("clock-*-vs-*.json"))]:
        obj=read(p)
        if "score" in obj:arenas[p.stem]={k:obj[k] for k in ("score","wins","losses","draws_or_truncations","games","paired_95_interval","seed")}|dict(source="raw/"+p.name)
    data["arena"]=arenas
    return data


def paragraphs(data):
    from artifact_evidence import paragraphs as artifact_paragraphs
    out=artifact_paragraphs(data["artifacts"])
    from public_history_evidence import paragraphs as history_paragraphs
    out+=history_paragraphs(data["public_history"])
    from learning_followup_evidence import paragraphs as followup_paragraphs
    out+=followup_paragraphs(data["learning_followup"])
    if "hand-comparison" in data:
        x=data["hand-comparison"];e=x["constructed"]["exact"];natural=x["normal"]
        out+=["","### 进化后能从对手的手牌推断什么","",
            f"原七副牌中的巫师带有手持军配团扇的伟丈夫。双方分别把手中印刷费用最高的三张相加，仅己方严格较高时破坏敌方全场随从。给定龙族固定 40 张、四张手牌均匀无放回、己方和为 17，穷举 {e['prior']['worlds']:,} 种物理起手。有可破坏的妖精时，清场使「对方持有约束的《正义》·伊兰翠」从 {e['prior']['high']:.1%} 更新到 {e['clear']['high']:.1%}，妖精存活则为 {e['survives']['high']:.1%}。同一信号对佐伊的互信息仅 {e['zoe_mutual_information_bits']:.4f} bit。敌场为空时，在本引擎的披露约定下不能从进化结果区分比较成功或失败。[官方卡面](https://shadowverse-wb.com/ja/deck/cardslist/card/?card_id=10502120) · [精确后验与对照]({x['raw']})",
            f"在 {x['constructed']['native_evolutions']:,} 次导入局面实际进化中，相同可见结果内没有泄露具体手牌身份。另从两份未修改的训练牌表正常开局 {natural['normal_resets']:,} 次，按预定持牌和出牌策略达成 {natural['reached']} 次可辨进化，{natural['cleared']} 次清场，{natural['ties']} 次费用相等且未清场；每次均逐步核对 Game 与 BatchEnv。[正常轨迹]({x['raw']})"]
    if "comparison-memory" in data:
        a=data["comparison-memory"];out.append(f"同一张牌还给出 v6.4 规则下的完整输入反例。第一次进化后玩家亲眼看见妖精是否被破坏。两边随后打同一张清场法术，执行相同的合法菜单动作；第 {a['first_equal_after_even_navigation_commands']} 个导航命令后，2,988 字节观测重新完全相同。下一回合，第二张伟丈夫进化前，行动方、全观测及合法掩码仍相同，完整审计仅有历史不同。实际费用分别为 17 对 6、17 对 29，同一进化在两个世界中分别破坏和保留露莉亚。这证明有界输入不能保存所有玩家可用的决策信息。[完整命令与两个结果]({a['raw']})")
    if data["mixed_changes"]:
        r=data["mixed_changes"]["10m_minus_1m"];lo,hi=r["paired_95"]
        out.append(f"246 个已证实的自然混合斩杀局面上，10M 相对 1M 完成率提高 {100*r['delta']:.1f} 个百分点。按原始牌组配对分层，以同一机会种子连同两种生成行为重采样，95% 区间为 [{100*lo:.1f}, {100*hi:.1f}]。只衡量已找到的斩杀题。[逐局预测](raw/mixed-lethal-small-10m.json)")
    for prefix,title in (("fusion-ppo-","训练时减少融合菜单重复"),("clock-ppo-","按回合或按命令折扣终局收益")):
        selected={k:r for k,r in data["runs"].items() if k.startswith(prefix)}
        if not selected:continue
        out+=["","### "+title,"","| 训练组 | 决策 | 完成对局 | 零奖终局 | 确认回到原局面 | 再选已确认的融合 | 完整 PPO 决策/秒 |","|---|---:|---:|---:|---:|---:|---:|"]
        for k,r in selected.items():
            f=r["fusion"];out.append(f"| [{k}]({r['source']}) | {r['decisions']:,} | {r['episodes']:,} | {r['truncations']} | {f.get('confirmed_returns',0) if prefix.startswith('fusion') else '—'} | {f.get('confirmed_begin_reselected',0) if prefix.startswith('fusion') else '—'} | {r['rate']:.1f} |")
        for k,r in data["arena"].items():
            if k.startswith("fusion")!=prefix.startswith("fusion"):continue
            lo,hi=r["paired_95_interval"];out.append(f"- {k} 在 {r['games']} 局的换边得分 {r['score']:.1%}，区间 {lo:.1%}–{hi:.1%}。[逐局结果]({r['source']})")
    if "clock-value-paired" in data:
        p=data["clock-value-paired"];out.extend(["","固定行为下的价值误差以同一批真实终局为目标。误差差为按回合训练减按命令训练，负号表示前者误差更小。","",
            "| 行为、己方已开始回合下限 | 按命令折扣 MSE 差 | 按回合折扣 MSE 差 | 未折扣胜负 MSE 差 |","|---|---:|---:|---:|"])
        for tag,axes in p["payload"]["results"].items():out.append("| "+tag+" | "+" | ".join(f"{axes[k]['turn_minus_command_critic_mse']:+.4f}" for k in ("command","turn","terminal"))+" |")
        out.append(f"[按牌组和机会种子配对的区间]({p['raw']})")
    return out
