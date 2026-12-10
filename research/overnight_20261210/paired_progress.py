"""Measure within-opportunity changes across frozen checkpoints on fixed opponents and puzzles."""
import json
from collections import Counter, defaultdict
from pathlib import Path
import random
from statistics import mean


def read(path):
    return json.loads(path.read_bytes())


def score_changes(parent, later):
    def cases(run):
        return {(r["deck_a"],r["deck_b"],r["seed"],r["agent_seat"]):r["score"] for r in run["cases"]}
    a,b=cases(parent),cases(later)
    if a.keys()!=b.keys() or parent["opponent_sha256"]!=later["opponent_sha256"]:
        raise ValueError("Fixed-opponent opportunities are not matched")
    pairs=defaultdict(list)
    for (i,j,seed,seat),score in a.items():
        pairs[i,j,seed].append(b[i,j,seed,seat]-score)
    grouped=defaultdict(list)
    for (i,j,_),pair in pairs.items():
        assert len(pair)==2
        grouped[i,j].append(mean(pair))
    strata=list(grouped.values())
    assert len({len(s) for s in strata})==1
    rng=random.Random(834117)
    samples=sorted(sum(sum(rng.choices(s,k=len(s)))/len(s) for s in strata)/len(strata) for _ in range(2000))
    def percentile(p):
        at=p*(len(samples)-1)
        f=at-int(at)
        return samples[int(at)]*(1-f)+samples[min(int(at)+1,len(samples)-1)]*f
    return dict(games=len(a),opportunity_pairs=len(pairs),score_parent=parent["score"],score_later=later["score"],
                delta=later["score"]-parent["score"],paired_95=[percentile(.025),percentile(.975)],
                improved=sum(b[k]>v for k,v in a.items()),declined=sum(b[k]<v for k,v in a.items()))


def tactical_changes(parent,later):
    if parent["suite_sha256"]!=later["suite_sha256"] or parent["puzzles"]!=later["puzzles"]:
        raise ValueError("Different tactical cases")
    families=defaultdict(Counter)
    for old,new in zip(parent["cases"],later["cases"]):
        assert old["family"]==new["family"]
        family=families[old["family"]]
        family["cases"]+=1
        family["gained"]+=int(new["complete"] and not old["complete"])
        family["lost"]+=int(old["complete"] and not new["complete"])
    ordered=[]
    for name,r in families.items():
        ordered.append(dict(family=name,**r,net_solved=r["gained"]-r["lost"]))
    ordered.sort(key=lambda r:(r["net_solved"],r["family"]))
    return dict(puzzles=parent["puzzles"],gained=sum(r["gained"] for r in ordered),lost=sum(r["lost"] for r in ordered),
                score_parent=parent["summary_equal_family"]["complete"],score_later=later["summary_equal_family"]["complete"],
                families=ordered)


def collect_progress(lab):
    raw=lab/"raw"
    out=[]
    for kind,parent_tactic in (("small","study-remaining"),("tiny","tiny-0001024")):
        key="scale" if kind=="small" else "tiny"
        board_parent=raw/(key+"-parent-vs-board.json")
        tactics_parent=raw/("stress-"+parent_tactic+".json")
        for m in (2,4,6,8,10):
            tag=f"{m}m"
            board=raw/f"{key}-{tag}-vs-board.json"
            tactics=raw/(f"stress-scale-{tag}.json" if kind=="small" else f"stress-tiny-extended-{tag}.json")
            if not board.exists() and not tactics.exists():
                continue
            row=dict(model=kind,milestone=m)
            for category,f,a,b in (("board",score_changes,board_parent,board),("tactical",tactical_changes,tactics_parent,tactics)):
                if a.exists() and b.exists():
                    row[category]=dict(source_parent=a.relative_to(lab).as_posix(),source_later=b.relative_to(lab).as_posix(),
                                       **f(read(a),read(b)))
            out.append(row)
    return out


def progress_table(rows):
    if not rows:
        return []
    lines=["","### 同一批机会上的能力变化","",
           "每行把当前检查点与其自己的 1M 父检查点比较。控场得分差按同一开局和双方座位配对，在牌组内重抽机会种子。残局给出 240 个固定题中从失败转为成功、从成功转为失败的题数。模板之间的差异可在原始归档查看。","",
           "| 策略与里程碑 | 对固定控场的得分差（百分点） | 95% 配对区间 | 新解 / 退步题数 | 完整斩杀率 |","|---|---:|---:|---:|---:|"]
    for row in rows:
        b=row.get("board");t=row.get("tactical")
        if b:
            delta=f"[{100*b['delta']:+.1f}]({b['source_later']})";lo,hi=b["paired_95"];ci=f"{100*lo:+.1f} 至 {100*hi:+.1f}"
        else:
            delta=ci="待测"
        flips=f"[{t['gained']} / {t['lost']}]({t['source_later']})" if t else "待测"
        score=f"{t['score_later']:.1%}" if t else "待测"
        lines.append(f"| {row['model']} {row['milestone']}M | {delta} | {ci} | {flips} | {score} |")
    return lines
