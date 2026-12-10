"""Aggregate comparable training checkpoints and paired evaluations, retaining underlying numeric evidence."""
from collections import Counter
import json
from pathlib import Path

def read(p):return json.loads(p.read_bytes())
def timeline(lab):
    raw=lab/"raw";records=[]
    folders=[p for p in raw.iterdir() if p.is_dir() and p.name in ("tiny-1m-local","tiny-h0-1m","tiny-extended","tiny-repeat-seed73")]
    for session in sorted(raw.glob("swb-research-*/results")):
        folders.extend(p for p in session.iterdir() if p.is_dir() and (p.name in ("learn","study-initial","study-remaining","memory-masked","memory-visible","scale-learn","leader-visible","leader-masked","belief-control","belief-learned") or p.name.startswith(("order-113-","order-229-"))))
    for folder in folders:
        specfile=folder/"run.json";updates=folder/"updates.jsonl"
        if not (specfile.is_file() and updates.is_file()):continue
        run=read(specfile);u=[]
        for line in updates.read_text().splitlines():
            try:u.append(json.loads(line))
            except ValueError:continue
        if not u:continue
        conf=run["spec"];decisions_per=conf["envs"]*conf["horizon"]
        cpts=sorted(folder.glob("update-*.pt"))
        last_checkpoint=int(cpts[-1].stem.split("-")[-1]) if cpts else None
        records.append(dict(run=folder.relative_to(lab).as_posix(),first_update=u[0]["update"],last_update=u[-1]["update"],
               total_model_exposure=u[-1]["update"]*decisions_per,local_segment_decisions=sum(r["decisions"] for r in u),
               local_segment_learner_decisions=sum(r["learner_decisions"] for r in u),segment_episodes=sum(r["episodes"] for r in u),
               local_segment_optimizer_steps=sum(r["optimizer_steps"] for r in u),last_durable_checkpoint=last_checkpoint,
               durable_model_exposure=last_checkpoint*decisions_per if last_checkpoint is not None else None,
               completed_segment=(folder/"summary.json").exists(),parameters=run["parameters"],envs=conf["envs"],horizon=conf["horizon"],
               seed=conf["seed"],history=conf["model"]["history"],source=updates.relative_to(lab).as_posix()))
    return records

def end_to_end_costs(lab,names,baseline):
    raw=lab/"raw";rows=[]
    for session,entry in names.items():
        d=raw/session;mode=entry["mode"]
        if entry.get("delta") is None or not (d/"released.json").is_file():continue
        if mode=="resume_pilot":
            folder=d/"results/learn";completed=sorted(folder.glob("update-*.pt"))
            if not completed or not (folder/"summary.json").is_file():continue
            spec=read(folder/"run.json")["spec"];n=int(completed[-1].stem[7:])*spec["envs"]*spec["horizon"]
            amount=baseline["balance"]-read(d/"released.json")["balance"]
            scope="首次基线至恢复完成，含早期失败、性能基准、重算、传输和评估"
        elif mode in ("obsstudy","memory_study","scale_small","scale_small_resume","board_study","leader_study","belief_study"):
            folders={"obsstudy":["study-initial","study-remaining"],"memory_study":["memory-masked","memory-visible"],
                     "scale_small":["scale-learn"],"scale_small_resume":["scale-learn"],"leader_study":["leader-visible","leader-masked"],
                     "belief_study":["belief-control","belief-learned"],
                     "board_study":[f"order-{seed}-{arm}" for seed in (113,229) for arm in ("masked","visible")]}[mode]
            n=0
            for label in folders:
                folder=d/"results"/label;weights=sorted(folder.glob("update-*.pt"))
                if not weights or not (folder/"run.json").is_file():continue
                r=read(folder/"run.json");spec=r["spec"]
                n+=max(0,int(weights[-1].stem[7:])-r.get("resumed_at_update",0))*spec["envs"]*spec["horizon"]
            amount=entry["delta"];scope="单次分配期间的账户差额，含其准备、基准、训练、传输和评估"
        else:continue
        if n:rows.append(dict(mode=mode,through=session,account_cu=amount,durable_new_decisions=n,
                       cu_per_million=amount*1e6/n,scope=scope,source=(d/"released.json").relative_to(lab).as_posix()))
    return rows

def critic_results(lab):
    result = []
    for path in sorted((lab / "raw").glob("critic-*.json")):
        experiment = read(path)
        if "cases" in experiment:
            result.append(dict(source=path.relative_to(lab).as_posix(), **{k:v for k,v in experiment.items() if k!="cases"}))
    return result


def critic_overview(runs):
    if not runs:
        return []
    lines = ["", "### 价值头在真实自博弈中的预测误差", "",
             "对每个检查点另跑 196 局，覆盖七副牌全部 49 种有序配对，各四个新种子。两边从同一冻结策略按概率采样。标签是当前行动者最终所得的 ±1 或 0，按剩余决策折扣 γ=0.99。先在每局内求均方误差，再对每局等权平均。不同模型会采到不同状态，因此各自与同轨迹恒预测 0 比较。末局距离只用于事后分组。区间按有序牌组分层、整局重抽样。", "",
             "| 模型 | 实测决策 | MSE | 零预测 MSE | MSE 差（95% 区间） | 距终局 1–8 步的差 | 距终局 33+ 步的差 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in runs:
        result=r["results"]; total=result["all"]; lo,hi=total["difference_paired_95"]
        name=Path(r["source"]).stem.removeprefix("critic-")
        lines.append(f"| [{name}]({r['source']}) | {total['decisions']:,} | {total['mse']:.3f} | {total['zero_mse']:.3f} | {total['difference']:+.3f}（{lo:+.3f} 至 {hi:+.3f}） | {result['1-8']['difference']:+.3f} | {result['33+']['difference']:+.3f} |")
    return lines


def transfer_results(lab):
    from random import Random
    runs = {}
    cases = {}
    for path in sorted((lab / "raw").glob("heldout-haven-*.json")):
        raw = read(path)
        if "cases" not in raw:
            continue
        name = path.stem.removeprefix("heldout-haven-")
        runs[name] = dict(source=path.relative_to(lab).as_posix(), **{k: raw[k] for k in ("checkpoint_sha", "summary", "trials")})
        cases[name] = {(r["familiar"], r["seed"], r["held_seat"], r["plays_haven"]): r["score"] for r in raw["cases"]}
        assert len(cases[name]) == len(raw["cases"])
    comparisons = []
    for a,b in (("tiny-1m","tiny-initial"),("small-1m","small-initial"),("small-1m","tiny-1m"),("tiny-h0-1m","tiny-1m"),
                ("tiny-4m","tiny-1m"),("tiny-10m","tiny-1m"),("scale-4m","scale-parent"),("scale-10m","scale-parent")):
        if a not in cases or b not in cases:
            continue
        assert cases[a].keys() == cases[b].keys()
        for plays,role in ((True,"play_heldout"),(False,"opp_heldout")):
            clusters = {}
            for key in cases[a]:
                deck,seed,seat,uses_heldout = key
                if uses_heldout == plays:
                    clusters.setdefault(deck,{}).setdefault(seed,[]).append(cases[a][key] - cases[b][key])
            assert len(clusters) == 7 and all(len(pair) == 2 for group in clusters.values() for pair in group.values())
            strata = [[sum(pair)/2 for pair in group.values()] for group in clusters.values()]
            difference = sum(sum(row)/len(row) for row in strata)/len(strata)
            rng = Random(32173)
            draws = sorted(sum(sum(rng.choices(row,k=len(row)))/len(row) for row in strata)/len(strata) for _ in range(4000))
            comparisons.append(dict(a=a,b=b,role=role,difference=difference,paired_95=[draws[99],draws[3899]]))
    return dict(runs=runs, comparisons=comparisons)


def transfer_overview(data):
    if not data["runs"]:
        return []
    lines = ["", "### 从未用于本次训练的主教牌组", "",
             "从三份历史存档取出相同的 40 张牌。本次自博弈的七副牌中没有主教，主教的 16 种牌有 13 种未出现在训练初始牌表。先通过两个引擎入口的 60 局、5,666 次决策对照，再用冻结的控场脚本测试。每列有 84 局，覆盖七种熟悉对局、六个机会种子和两种牌组先后手。区间按熟悉职业对局分层、同种子换边成对重抽样。这里只留出了一副牌，对未知单卡效果的官方一致性仍需单验。[牌表与入口核查](raw/heldout-haven-qualified.json)",
             "", "| 冻结模型 | 自己使用主教（95% 区间） | 对手使用主教（95% 区间） |", "|---|---:|---:|"]
    for name,row in data["runs"].items():
        cells=[]
        for key in ("play_heldout","opp_heldout"):
            result=row["summary"][key]; lo,hi=result["deck_stratified_paired_95"]
            if result["score"] in (0., 1.):
                bound = .05**(1/(result["games"]//2))
                lo,hi = (bound,1.) if result["score"] else (0.,1-bound)
                cells.append(f"{result['score']:.1%}（单侧 {lo:.1%}–{hi:.1%}）")
            else:
                cells.append(f"{result['score']:.1%}（{lo:.1%}–{hi:.1%}）")
        lines.append(f"| [{name}]({row['source']}) | {' | '.join(cells)} |")
    lines.extend(["", "在相同牌组、种子、先后手及模型持有职业上逐局相减。以下是得分变化与 95% 配对区间，单位为百分点。", "",
                  "| 模型比较 | 自己使用主教 | 对手使用主教 |", "|---|---:|---:|"])
    for a,b in dict.fromkeys((r["a"],r["b"]) for r in data["comparisons"]):
        cells=[]
        for r in (r for r in data["comparisons"] if r["a"]==a and r["b"]==b):
            lo,hi=r["paired_95"];cells.append(f"{100*r['difference']:+.1f}（{100*lo:+.1f} 至 {100*hi:+.1f}）")
        lines.append(f"| {a} 对 {b} | {' | '.join(cells)} |")
    return lines


def overview(lab,manifest):
    raw=lab/"raw";out=["","### 学习轨迹","","每局双方行动与额外选择均计入决策，历史对手的行动从 policy loss 中排除。下表的累计经验按模型最后一次更新编号计算，中断前后重复走过的更新不会叠加进模型经验。实际付费仍包含重算。","","| 运行 | 训练种子 | 日志段总决策 | 本段策略样本 | 最后可恢复累计决策 |","|---|---:|---:|---:|---:|"]
    for row in manifest["learning_timeline"]:
        durable=f"{row['durable_model_exposure']:,}" if row["durable_model_exposure"] is not None else "等待检查点"
        fname="/".join(row["run"].split("/")[1:]).replace("/results/"," / ")
        out.append(f"| [{fname}]({row['source']}) | {row['seed']} | {row['local_segment_decisions']:,} | {row['local_segment_learner_decisions']:,} | {durable} |")
    for tag,title in [("tiny-h0-vs-h24","同为 1M 的 Tiny，H0 对 H24"),("remaining-vs-initial-deck","当前可知牌堆对起始牌表"),
                      ("memory-visible-vs-masked","读取公开死亡统计对同参数屏蔽组"),("tiny-extended-vs-1m","扩展 Tiny 对冻结的 1M Tiny"),
                      ("leader-visible-vs-masked","v6 主战者修正可见对同参数屏蔽组"),
                      ("order-113-visible-vs-masked","场上位置可见对屏蔽组，训练种子 113"),
                      ("order-229-visible-vs-masked","场上位置可见对屏蔽组，训练种子 229")]:
        found=[r for r in manifest["arena"] if Path(r["source"]).stem==tag]
        if found:
            r=found[-1];ci=r["paired_95_interval"]
            out+=["",f"{title}，{r['games']} 局换边得分 {r['score']:.2%}，95% 区间 {ci[0]:.2%}–{ci[1]:.2%}。[原始评估]({r['source']})"]
    extreme=[r for r in manifest["arena"] if r.get("extreme_one_sided_95") and Path(r["source"]).stem=="small-1m-vs-frozen-init"]
    if extreme:
        r=extreme[0];lo,hi=r["extreme_one_sided_95"]
        out+=["",f"Small 对自身冻结初始化取得 {r['wins']}/{r['games']} 胜。所有 {r['paired_scenarios']} 对的结果相同，普通重抽样会退化为零宽区间。在各机会种子独立、牌组等权的假设下，全部换边对均满分的概率不超过总体平均对局得分的 {r['paired_scenarios']} 次方；据此得到单侧 95% 下界 {lo:.2%}。该界针对这组对手和七副牌。"]
    behaviors=[r for r in manifest["arena"] if "behavior" in r]
    if behaviors:
        out+=["","在另一组固定 face 对战中统计贪心策略的实际选择。模型的初始化方式可以让某些动作几乎从不被选择，因此与初始策略对战的得分需要结合这些分母理解。","","| 被测策略 | 对 face 得分 | 普通出牌次数 | 有可出牌时结束回合 | 可攻击领袖时实际攻击 |","|---|---:|---:|---:|---:|"]
        for r in sorted(behaviors,key=lambda v:v["source"]):
            b=r["behavior"];name=Path(r["source"]).stem.removeprefix("behavior-")
            out.append(f"| [{name}]({r['source']}) | {r['score']:.1%} | {b['played_hand_card']:,} | {b['ended_with_playable_hand_card']:,}/{b['had_playable_hand_card']:,} | {b['took_face_attack']:,}/{b['had_face_attack']:,} |")
    t=raw/"checkpoint-tournament.json"
    if t.exists():
        r=read(t);names=[k for k in r["order"] if k in r["available"]]
        if r["edges"]:
            out+=["","相同保留种子下的冻结策略对局，单元格为行策略的得分。每条已测边使用 224 局，反向格由换边对照取补数。对角格按对称性填 50%。[原始矩阵与区间](raw/checkpoint-tournament.json)","",
                  "| 行策略 | "+" | ".join(names)+" |","|---|"+"---:|"*len(names)]
            for a in names:
                out.append("| "+a+" | "+" | ".join("待测" if r["matrix"][a][b] is None else f'{r["matrix"][a][b]:.1%}' for b in names)+" |")
    return out
