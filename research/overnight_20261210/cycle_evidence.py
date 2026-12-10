"""Game-cluster uncertainty for navigation overhead and summaries of paired interventions."""
from pathlib import Path
import json
import numpy as np


def summarize(raw):
    results={}
    for label in ("uniform","small4m"):
        p=raw/f"fusion-cycle-exposure-{label}.json"
        if not p.is_file():continue
        src=json.loads(p.read_bytes());data=src["cases"]
        rows=sorted(data,key=lambda r:(r["a"],r["b"],r["trial"]))
        counts=np.array([[2*r["flags"].get("immediate_repeated_pairs_exact_view",0),r["flags"]["commands"]] for r in rows]).reshape(49,-1,2)
        rng=np.random.default_rng(436301);r=counts.shape[1]
        draws=rng.integers(r,size=(4000,49,r))
        samples=counts[np.arange(49)[None,:,None],draws]
        totals=samples.sum((1,2));frac=totals[:,0]/totals[:,1]
        equal_game=(samples[:,:,:,0]/samples[:,:,:,1]).mean((1,2))
        results[label]=dict(source="raw/"+p.name,games=src["games"],commands=src["counts"]["commands"],truncated=src["truncated"],
            exact_games=src["games_with_exact_repeat"],exact_pairs=src["counts"].get("immediate_repeated_pairs_exact_view",0),
            by_command=src["fraction_of_commands_exact_repeat"],by_command_95=np.quantile(frac,[.025,.975]).tolist(),
            by_game=float((counts[:,:,0]/counts[:,:,1]).mean()),by_game_95=np.quantile(equal_game,[.025,.975]).tolist())
    for tag in ("replication","heldout"):
        p=raw/("fusion-cycle-"+tag+".json")
        if p.is_file():results[tag]={k:v for k,v in json.loads(p.read_bytes()).items() if k!="cases"}|dict(source="raw/"+p.name)
    p=raw/"fusion-cycle-law.json"
    if p.is_file():
        src=json.loads(p.read_bytes())
        results["law"]={label:[r["policies"][label]["temperatures"]["1.0"] for r in src["cases"]] for label in ("1m","4m","10m")}|dict(source="raw/"+p.name)
    p=raw/"menu-cycles.json"
    if p.is_file():
        a=json.loads(p.read_bytes());results["replay"]=dict(games=a["archived_games"],capped=a["archived_capped"],matched=sum(r["match_archived_result"] for r in a["cases"]),
            range=[min(r["full_view_revisits"] for r in a["cases"]),max(r["full_view_revisits"] for r in a["cases"])],source="raw/"+p.name)
    return results


def paragraphs(e):
    lines=[]
    if "replay" in e:
        a=e["replay"]
        lines+=["","### 一步计数如何受到融合菜单的影响","",
            f"Small 10M 对固定控场的 {a['games']} 局最高分策略有 {a['capped']} 局达到 2,000 次命令上限。逐步重放全部相符。模型交替选择打开融合和取消融合，每局 {a['range'][0]:,}–{a['range'][1]:,} 次重访相同的完整玩家输入、合法掩码和行动方。两步后双方实际游戏区域与机会随机数亦相同，内部请求序号等记账仍会推进。[逐局复现]({a['source']})"]
    if "small4m" in e and "uniform" in e:
        lines+=["","| 392 局每行为 | 至少一次严格重复的局数 | 两步重复占全部命令（95% 区间） | 各局先取占比再平均 | 游戏截断 |","|---|---:|---:|---:|---:|"]
        for k,label in (("uniform","均匀"),("small4m","Small 4M 按训练策略采样")):
            r=e[k];lo,hi=r["by_command_95"]
            lines.append(f"| [{label}]({r['source']}) | {r['exact_games']} | {r['by_command']:.1%} [{lo:.1%}, {hi:.1%}] | {r['by_game']:.2%} | {r['truncated']} |")
        lines.append("分母会改变结论。少数很长的对局占据大量 PPO 样本。整局重采样区间对每种牌组配对分层，只覆盖本批机会的统计波动。")
    if "law" in e:
        a=e["law"];q=a["10m"]
        survival=[r["probability_all_full_pairs_to_step_cap"] for r in q]
        loops=[r["expected_completed_loops"] for r in q]
        lines.append(f"在已经进入稳定循环的四个局面，设打开该融合的概率为 p、取消概率为 q，独立采样时连续 k 次回到原局面的概率为 (pq)ᵏ。Small 10M 温度 1 下，直到选择其他动作之前的平均循环次数在四局中从 {min(loops):.1f} 到 {max(loops):.1f} 不等；从取样点一直重复到步数上限的条件概率从 {min(survival):.1%} 到 {max(survival):.1%}。这是给定局面的策略概率。每种权重及局面另有 64 次真实引擎采样核对。[条件概率与原生采样]({a['source']})")
    for tag,label in (("replication","原 224 个开局"),("heldout","修正规则后的独立开局")):
        if tag not in e:continue
        r=e[tag];a,b=r["totals"]["raw"],r["totals"]["guarded"];lo,hi=r["delta"]["paired_95"]
        lines.append(f"{label}的 {r['pairs']} 对平行比赛中，只有玩家刚打开并取消同一融合、且完整输入和掩码逐字节回到原样时，才在策略内改选其他合法动作。{r['intervened_games']} 局触发，截断从 {a['truncations']} 到 {b['truncations']}，累计决策从 {a['commands']:,} 到 {b['commands']:,}；最终得分差 {100*r['delta']['mean']:+.1f} 个百分点，95% 区间 [{100*lo:+.1f}, {100*hi:+.1f}]。[成对实战]({r['source']})")
    return lines
