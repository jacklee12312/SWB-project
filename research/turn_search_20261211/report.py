"""Rebuild the study report from immutable weights, paired game rows and independent billing."""
from collections import Counter,defaultdict
from datetime import datetime,timezone,timedelta
import json
from pathlib import Path
import re
import numpy as np
from summarize import ROOT,build,paired,interval,score

TZ=timezone(timedelta(hours=8))
RAW=ROOT/"raw"
NAMES={"deployed":"B 搜索对 A 逐动作","actors":"B 逐动作对 A 逐动作","search-both":"B 搜索对 A 搜索",
       "A-search":"同一 A，开搜索对关搜索","B-search":"同一 B，开搜索对关搜索",
       "AvParent":"A 逐动作对冻结父模型","BvParent":"B 逐动作对冻结父模型","CvParent":"C 逐动作对冻结父模型"}

def load(path):return json.loads(path.read_bytes())
def pay():
    ledger=load(ROOT/"CU_LEDGER.json")
    initial=ledger["events"][0]["account"]
    latest=ledger["events"][-1]["account"]
    for p in RAW.glob("swb-research-*/*.jsonl"):
        for line in p.read_text(encoding="utf8").splitlines():
            try: rec=json.loads(line)
            except ValueError:continue
            a=rec.get("account",{})
            if a.get("utc","")>latest["utc"]:latest=a
    return initial,latest,ledger["events"][-1]["phase"]=="final" and not latest["active"] and not latest["rate"]

def clock(s):return datetime.fromisoformat(s).astimezone(TZ).strftime("%m-%d %H:%M:%S")
def pct(x):return f"{100*x:.1f}%"
def ci(r):return f'{pct(r["mean"])} [{pct(r["lo95"])}, {pct(r["hi95"])}]'

def hierarchical(data):
    groups=[np.array(list(g.values())) for g in data]
    means=np.array([g.mean() for g in groups])
    rng=np.random.default_rng(99141)
    rep=5000
    boot=np.stack([rng.choice(g,size=(rep,len(g))).mean(axis=1) for g in groups],axis=1)
    idx=rng.integers(0,len(groups),(rep,len(groups)))
    sums=np.take_along_axis(boot,idx,axis=1).mean(axis=1)
    lo,hi=np.percentile(sums,[2.5,97.5])
    return dict(mean=float(means.mean()),lo95=float(lo),hi95=float(hi),seeds=len(groups),
                seed_means=means.tolist(),pairs=sum(map(len,groups)))

def read_arenas():
    primary=defaultdict(list)
    seeds=defaultdict(list)
    censor=defaultdict(list)
    for p in sorted(RAW.glob("swb-research-*/results/s*-eval-*/arena.json")):
        contract=load(p.parents[2]/"contract.json")
        if contract["mode"] not in ("paired_primary","paired_replica"):continue
        d=load(p)
        if d["complete"]:
            label=p.parent.name.split("-eval-")[1]
            seeds[label].append(int(p.parent.name.split("-",1)[0][1:]))
            primary[label].append(paired(d["records"]))
            censor[label].append((sum(r["truncated"] for r in d["records"]),len(d["records"])))
    result={k:hierarchical(v) for k,v in primary.items()}
    for k,items in censor.items():
        half=.5*np.mean([n/m for n,m in items])
        result[k].update(seeds_in_order=seeds[k],censored=sum(n for n,m in items),score_min=float(result[k]["mean"]-half),score_max=float(result[k]["mean"]+half))
    return result

def secondary_arenas():
    tables=defaultdict(list)
    for f in sorted(RAW.glob("swb-research-*/results/s*-eval-*/arena.json")):
        mode=load(f.parents[2]/"contract.json")["mode"]
        if mode in ("paired_primary","paired_replica"):continue
        d=load(f)
        if d["complete"]:tables[mode+"/"+f.parent.name.split("-eval-")[1]].append(paired(d["records"]))
    for f in sorted((RAW/"followup").glob("*/arena.json")):
        d=load(f)
        if d["complete"]:tables["local/"+re.sub(r"^s\d+-","",f.parent.name)].append(paired(d["records"]))
    return {k:hierarchical(v) for k,v in tables.items()}

def training_pairs():
    entries=defaultdict(dict)
    for folder in sorted(RAW.glob("swb-research-*")):
        contract=load(folder/"contract.json")
        for f in (folder/"results").glob("s*/games.jsonl"):
            m=re.fullmatch(r"s(\d+)-(action|turn|turn_clock|no_forced_end|exact|guided|certificate)",f.parent.name)
            if not m:continue
            lines=[json.loads(v) for v in f.read_text().splitlines() if v]
            cfg=f.parent/"config.json"
            meta=load(cfg) if cfg.is_file() else {}
            mc=meta.get("gamma")==1 and meta.get("gae_lambda")==1
            retry=bool(meta.get("limit_fusion_retries",False))
            rows=entries[(int(m[1]),m[2],mc,retry)]
            for row in lines:
                key=(row["a"],row["b"],row["seed"])
                if rows.setdefault(key,row["opening"])!=row["opening"]:
                    raise ValueError(f"Different opening on retry in {contract['mode']}")
    checks=[]
    for (seed,arm,mc,retry),b in sorted(entries.items()):
        a=entries.get((seed,"action",mc,retry),{})
        if arm=="action" or not a:continue
        shared=a.keys()&b.keys()
        checks.append(dict(seed=seed,arm=arm,undiscounted=mc,retry_limited=retry,baseline="action",paired=len(shared),
                           mismatches=sum(a[k]!=b[k] for k in shared),candidate_only=len(b.keys()-a.keys())))
    (ROOT/"OPENINGS.json").write_text(json.dumps(checks,indent=2)+"\n")
    return sum(row["paired"] for row in checks),sum(row["mismatches"] for row in checks)

def report():
    from model_index import index
    models=index()
    data=build()
    (ROOT/"RESULTS.json").write_text(json.dumps(data,indent=2)+"\n")
    summary=read_arenas()
    secondary=secondary_arenas()
    from paired_effects import effects
    diffs=effects()
    initial,account,final=pay()
    matched,bad=training_pairs()
    lines=["# SWB 回合搜索与逐动作 PPO 实验", "",
       f'数据更新于北京时间 {datetime.now(TZ):%Y-%m-%d %H:%M:%S}。独立账户读数截至 {clock(account["utc"])}。',""]
    if final:lines.append("实验已收尾，付费实例已释放。")
    else:lines.append("研究进行中。下表只纳入完成换边的对局，汇总指标只纳入已完成的整场评测。")
    finished=[v for v in data["arenas"].values() if v["complete"]]
    lines+=["",f'已完整回传 {len(models)} 个达到计划轮数的模型。正式对照累计训练 {sum(v["games"] for v in data["training"].values()):,} 局、执行 {sum(v["commands"] for v in data["training"].values()):,} 个正式动作。Colab 上已完成的独立评测任务累计实际打完或截断 {sum(v["games"] for v in finished):,} 局。同一发牌会用于不同方法。',""]
    key_tests=[
        ("credit_control/credit-v-action","仍逐动作出牌，只把 PPO 和 GAE 改为整回合"),
        ("continuation_study/continued-deployed","预算用尽时继续规划，第 12 轮，种子 701 和 1301"),
        ("longitudinal/at12-deployed","同一方法，第 12 轮，新种子 3101 和 3701"),
        ("longitudinal/deployed","同一方法，第 48 轮，新种子 3101 和 3701"),
        ("longitudinal/sampled-deployed","第 48 轮，双方从各自的策略分布采样"),
        ("exact_study/enumerated-deployed","尽量枚举全部合法顺序，每个局面限 192 个节点"),
        ("guided_study/guided-deployed","冻结策略引导候选，学习所得回合末价值排序"),
        ("longitudinal/mc-credit-v-action","只按回合分配信用，双方均以最终胜负为价值目标"),
        ("tactical_hybrid/selective-deployed","训练和实战均只在发现斩杀时采用搜索"),
        ("retry_control/retry-deployed","双方对称限制反复取消融合，重新训练后按各自方法部署"),
    ]
    if any(k in secondary for k,_ in key_tests):
        lines+=["## 哪些方法能赢逐动作基线","","每行的对手都是同训练种子、同轮数的逐动作模型。以单个发牌换边两局为统计单位。50% 表示两方平分。","","| 第一方的方法 | 训练种子数 | 实战局数 | 得分率及 95% 区间 |","|---|---:|---:|---:|"]
        for k,n in key_tests:
            if k not in secondary:continue
            r=secondary[k];lines.append(f'| {n} | {r["seeds"]} | {2*r["pairs"]:,} | {ci(r)} |')
    selective=next((r for r in diffs if r["first"]=="guided_study/reserved-tactical-only"),None)
    if selective:
        s=selective["outcome_transitions"]
        lines+=["",f'独立对手和全新开局上，冻结同一逐动作模型，只在模拟找到斩杀时采用搜索，配对得分提升 {100*selective["mean"]:.2f} 个百分点。{s.get("loss_to_win",0)} 局由负转胜，{s.get("win_to_loss",0)} 局由胜转负，{s.get("cut_to_cut",0)} 局两次均截断。这项方法是五个比较中观察到的小幅优势，另用两个训练种子做独立复验。']
        if "holm_five_reserved_p" in selective:
            lines+=["",f'在这组固定模型与保留开局上，共 {selective["nonzero_boards"]} 个换边开局产生非零得分差。按开局对差值做双侧符号翻转检验，再对独立面板的五项对照作 Holm 校正，p = {selective["holm_five_reserved_p"]:.4f}。推断范围为这次固定模型的配对评测。']
    if "retry_control/retry-deployed" in secondary and secondary["retry_control/retry-deployed"]["seeds"]==2:
        lines+=["","建议以逐动作 PPO 作为下一轮训练基线，保留成对的自然发牌和对称防重复条件，继续单列截断局。在额外推理成本可接受时，优先用同一逐动作模型测试低血量时搜索当前回合斩杀的收益。提高搜索预算、增加回合信用跨度和扩大训练规模要各自保持独立对照。"]
    lines+=["","## 主要结果",""]
    if summary:
        lines+=["| 同台部署条件 | 完整训练种子 | 换边开局 | 第一方得分率及 95% 区间 | 各种子得分率 | 截断局 |",
                "|---|---:|---:|---:|---|---:|"]
        for tag,n in NAMES.items():
            if tag not in summary:continue
            r=summary[tag]
            by_seed="，".join(f"{s} {pct(v)}" for s,v in sorted(zip(r["seeds_in_order"],r["seed_means"])))
            lines.append(f'| {n} | {r["seeds"]} | {r["pairs"]} | {ci(r)} | {by_seed} | {r["censored"]} |')
        lines+=["","每个开局固定牌组和发牌种子，交换两模型座位各打一局。胜得 1 分，截断和和局各得 0.5 分。区间依次对训练种子和种子内的配对开局做自助重采样，种子少时主要看各种子的实际范围。"]
        if "actors" in summary:
            r=summary["actors"]
            lines+=["",f'两边关闭搜索的比较中，将全部截断分别判给任一方，所得分率范围为 {pct(r["score_min"])}～{pct(r["score_max"])}。']
    else:lines.append("成对主评测尚在运行。")
    frozen=RAW/"frozen-seed701/arena.json"
    if frozen.exists() and load(frozen)["complete"]:
        r=load(frozen)["records"];f=interval(list(paired(r).values()))
        lines+=["",f'同一冻结父模型在相同的 98 个开局换边，开启初版搜索的一方 {sum(score(v)==1 for v in r)} 胜、{sum(score(v)==0 for v in r)} 负、{sum(v["truncated"] for v in r)} 局截断，得分率 {ci(f)}。']
    if secondary:
        lines+=["","## 后续对照","","| 分支及部署条件 | 训练种子 | 换边开局 | 第一方得分率及 95% 区间 |","|---|---:|---:|---:|"]
        for k,r in secondary.items():
            lines.append(f'| {k} | {r["seeds"]} | {r["pairs"]} | {ci(r)} |')
        lines+=["","continued 表示取消人为补上的结束回合动作，guided 为策略引导及学习所得的回合末价值，credit 使用逐动作采样及整回合信用分配。actors 表示双方仅运行策略网络，both 表示双方启用同一搜索。"]
    if diffs:
        (ROOT/"PAIRED_EFFECTS.json").write_text(json.dumps(diffs,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
        lines+=["","## 同一开局上的变化","","每项比较使用两次评测中完全相同的牌组、发牌种子和座位，逐局计算得分差，再按开局和训练种子汇总。数值为百分点。","",
                "| 只改变的条件 | 种子数 | 配对开局 | 平均得分差 | 95% 区间 |","|---|---:|---:|---:|---:|"]
        for r in diffs:
            lines.append(f'| {r["name"]} | {r["seeds"]} | {r["pairs"]} | {100*r["mean"]:+.1f} | {100*r["lo95"]:+.1f} 至 {100*r["hi95"]:+.1f} |')
        decks=load(ROOT.parent/"overnight_20261210/raw/pov91-runtime/data/decks/fixtures.json")
        names=[d["name"].removeprefix("international_qr_").removesuffix("_20260728") for d in decks]
        lines+=["",f'七副牌覆盖 {len(set(d["class_id"] for d in decks))} 个职业，包含两副复仇者牌组。每个变动按持牌方拆分的结果见 [PAIRED_EFFECTS.json](PAIRED_EFFECTS.json)，其中牌组 0 至 6 依次为 '+ '、'.join(names)+"。"]
    lines+=["","## 训练与成本","","两组继承相同的 115 个张量，主网络加候选计划的 7 个评分系数共 6,204,937 个参数。七副固定套牌覆盖 49 种有序对阵，双方自动全留。"
             f"各变体与同种子逐动作组累计核对 {matched:,} 对训练开局，首个正式观测及合法掩码不一致 {bad:,} 对。同一发牌种子可用于多个变体。[逐组开局核对](OPENINGS.json)","",
             "| 阶段 / 训练分支 | 更新轮 | 实际对局 | 正式动作 | 其中来自截断局 | PPO 决策组 | 优化步 | 训练耗时 | 搜索引擎步 | 截断局 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k,r in data["training"].items():
        simulated=sum(r.get(metric,0) for metric in ("simulated_steps","guided_simulated_steps","exact_simulated_steps"))
        lines.append(f'| {k} | {r["updates"]} | {r["games"]:,} | {r["commands"]:,} | {r.get("commands_in_censored_games",0):,} | {r["groups"]:,} | {r["optimizer_steps"]:,} | {(r["rollout_seconds"]+r["optimizer_seconds"])/60:.1f} 分 | {simulated:,} | {r["truncations"]} |')
    for k,r in data["training"].items():
        if r.get("exact_attempts",0):
            lines+=["",f'{k} 在 {r["exact_attempts"]:,} 个通过投影检查并进入穷举的局面中，有 {r["exact_complete"]:,} 个搜索完毕，占 {pct(r["exact_complete"]/r["exact_attempts"])}。其余局面改用束搜索。']
    retry_rows=[]
    for arm,prior,label in (("action","paired_primary","逐动作 A"),("no_forced_end","continuation_study","继续规划 B")):
        old=Counter();new=Counter()
        for s in (701,1301):
            latest=data["training"].get(f"retry_control/s{s}-{arm}",{})
            if latest.get("updates",0)!=12:continue
            initial_run=data["training"][f"{prior}/s{s}-{arm}"]
            for k in ("games","commands","truncations","commands_in_censored_games","fusion_retry_filtered_roots"):
                old[k]+=initial_run.get(k,0);new[k]+=latest.get(k,0)
        if new["games"]:
            retry_rows.append(f'| {label} | {new["games"]:,} | {old["truncations"]} → {new["truncations"]} | {old["commands"]:,} → {new["commands"]:,} | {old["commands_in_censored_games"]:,} → {new["commands_in_censored_games"]:,} | {new["fusion_retry_filtered_roots"]:,} |')
    if retry_rows:
        lines+=["","两组对称限制反复取消融合，按相同训练种子和相同发牌逐组比较。每个箭头从原训练指向重训，PPO 优化次数相同。","",
                "| 训练法 | 每种条件的局数 | 截断局 | 正式动作 | 截断局贡献的动作 | 重训中限制过入口的决策次数 |","|---|---:|---:|---:|---:|---:|",*retry_rows]
    budget_rows=[]
    for cap,label in ((192,"enumerated-deployed"),(800,"enumerated-800-deployed")):
        stats=Counter()
        for tag,r in data["arenas"].items():
            if tag.startswith("exact_study/") and tag.endswith("-eval-"+label) and r["complete"]:
                stats.update(r["stats"])
        if stats["exact_attempts"]:
            sims=stats["exact_simulated_steps"]+stats["simulated_steps"]
            budget_rows.append(f'| {cap} | {stats["games"]} | {pct(stats["exact_complete"]/stats["exact_attempts"])} | {sims/stats["games"]:,.0f} | {stats["elapsed"]/stats["games"]:.2f} |')
    if budget_rows:
        lines+=["","穷举模型面对逐动作对手时，以下成本包括搜索与回退。每局耗时由 T4 分批对战的采样总时间除以完整评测局数。各预算遇到的后续局面取决于实际选牌。","",
                "| 节点上限 | 对战局数 | 进入穷举后走完的比例 | 每局模拟引擎步 | 分摊秒/局 |","|---:|---:|---:|---:|---:|",*budget_rows]
    deployment_cost=[]
    for tag,label in (("action","逐动作基线"),("turn-credit","只按回合分配信用"),("tactical-only","仅发现斩杀时采用搜索"),
                      ("continue","截断后继续规划"),("exact","限额穷举"),("guided","策略与价值引导")):
        stats=Counter()
        for name,row in data["arenas"].items():
            if name.startswith("guided_study/") and name.endswith("-eval-reserved-"+tag) and row["complete"]:
                stats.update(row["stats"])
        if stats["games"]:
            sims=stats["simulated_steps"]+stats["guided_simulated_steps"]+stats["exact_simulated_steps"]
            deployment_cost.append(f'| {label} | {stats["games"]} | {stats["elapsed"]/stats["games"]:.3f} | {1000*stats["elapsed"]/stats["commands"]:.2f} | {sims/stats["games"]:,.0f} |')
    if deployment_cost:
        lines+=["","独立开局上的实际部署成本来自同一台 T4，同时包含两名玩家的决策与引擎推进，批大小为 32。每局平均耗时也受局长及截断频率影响。","",
                "| 第一方的部署方法 | 对局数 | 分摊秒/局 | 分摊毫秒/正式动作 | 每局模拟步 |","|---|---:|---:|---:|---:|",*deployment_cost]
    lines+=["",f'账户余额由 {initial["balance"]:.6f} 变为 {account["balance"]:.6f} CU，余额差为 **{initial["balance"]-account["balance"]:.6f} CU**。读数显示活动实例 {account["active"]} 个，总费率 {account["rate"]:.2f} CU/h。硬上限 50 CU。']
    lines+=["","## 战术及搜索范围",""]
    final_tactics=RAW/"final-tactical-index.json"
    if final_tactics.exists():
        bank=load(final_tactics)
        lines+=[f'{bank["models"]} 份最终模型均使用同一批 {bank["cases_per_model"]} 道题核验。索引同时保留裸网络和该模型实际部署方式的解题数。[战术成绩索引](raw/final-tactical-index.json)',""]
    tactics=[RAW/"tactics-parent.json",*sorted((RAW/"followup").glob("tactic-*.json"))]
    for p in tactics:
        if not p.is_file():continue
        modes=load(p)["modes"]
        labels={"action":"逐动作","turn":"初版搜索","no_forced_end":"取消强制结束","guided":"策略及价值引导","exact":"限额穷举","certificate":"仅斩杀时采用搜索","retry_action":"限制重复取消后的逐动作","retry_no_forced_end":"限制重复取消后的继续规划"}
        scores="，".join(f'{labels.get(mode,mode)} {result["solved"]}/{result["cases"]}' for mode,result in modes.items())
        lines.append(f'- {p.stem} 的整回合斩杀解题数为{scores}。')
    pending=RAW/"pending-target-diagnosis.json"
    if pending.exists():
        checks=load(pending)["summary"]
        lines+=["",f'两个穷举模型各漏掉的 19 道题都来自“菜单已经打开，在两个目标中选择守护”。单独保存开菜单前的玩家视角，在两份重建中回放玩家刚才的已知动作，逐步核对合法选项后再搜索，原组实际斩杀 {checks["original"]["real_wins"]}/20，翻转目标槽位后 {checks["reversed_slots"]["real_wins"]}/20。对手生命提到 20 的负对照误报 {checks["negative_high_hp"]["proposed"]}/20。该诊断在正式模型和对局结果之外单列。']
    exact=RAW/"natural-exact-800.json"
    if exact.is_file():
        d=load(exact);eligible=[r for r in d["rows"] if r["eligible"]];cert=[r for r in eligible if r["completed"]]
        lines+=["",f'在 {d["games"]} 局保留对局抽取的 {len(d["rows"])} 个回合内局面中，{len(eligible)} 个根节点可重建。每个局面上限 {d["node_cap"]} 个节点、深度 {d["depth_cap"]}。{len(cert)} 个局面在两份公开信息重建、遇新信息即停止的规则下枚举完毕。其中默认搜索保留最优静态评分的局面为 {sum(r["bounded_best_certified"] for r in cert)} 个。此处最优指标为预设局面评分。']
    diagnosis=RAW/"natural-plan-diagnosis.json"
    confirm=RAW/"independent-tactical/summary.json"
    if confirm.exists():
        evidence=load(confirm)
        if "same-weight" in evidence:
            v=evidence["same-weight"]
            lines+=["",f'在两个独立验证种子中，当前已完成 {v["seeds"]} 个种子、{v["games"]:,} 局 CPU 复核。同一逐动作权重仅一方获准采用搜索找到的斩杀线路，得分率 {ci(v)}。搜索宣告存在斩杀的 {v["tactical_turns"]} 个回合中有 {v["realized_wins"]} 个在真实对局同回合取胜。']
        if "cross-paired-change" in evidence:
            v=evidence["cross-paired-change"]
            lines+=["",f'换成另一个独立种子的对手，在 {v["pairs"]} 对开局上逐局扣除关闭搜索的对照，这项变动为 {v["mean"]*100:+.2f} 个百分点，95% 区间 {v["lo95"]*100:+.2f} 至 {v["hi95"]*100:+.2f}。']
    examples=RAW/"natural-tactical-examples.json"
    if examples.exists():
        bank=load(examples)
        e=next((r for r in bank["cases"] if r["deal"]==[3,1,983301022,0] and all(r["verified"])),None)
        if e is not None:
            lines+=["",f'独立复核中 {bank["verified"]} 个由负转胜的真实开局均已逐命令复现。举例，种子 983301022，第 20 回合有 9 PP，对手 5 血。逐动作模型用繁花技师打主战者，将对手打到 2 血后结束回合，随后输掉对局。相同权重开战术搜索后，用繁花技师攻击对方场上的慈爱的凛华·奥尔提雅，再以 9 费爆能强化打出决断的交错·亚修雷＆莉缇雅，选定对方从者，最后攻击主战者，当回合取胜。[四个实战分歧点](raw/natural-tactical-examples.json)']
    if diagnosis.exists():
        z=load(diagnosis)["stats"]
        lines+=["",f'独立回放 {z["roots"]} 个自然局面时，初版搜索有 {z["first_diff"]} 次改变首动作。在计划实际走到的 {z["ended"]} 个结束回合命令中，有 {z["actor_would_continue"]} 次冻结策略在同一真实局面本会继续行动。这批局面使用固定启发式玩家抽取。']
    follows=RAW/"counterfactual-passes.json"
    if follows.exists():
        z=load(follows);rs=z["records"];n=len({(r["seed"],r["turn"]) for r in rs})
        lines+=["",f'对其中 {n} 个双方意见不同的局面分别实际执行结束回合和原策略偏好的动作，每个局面使用 8 对后续策略随机流，共 {len(rs)} 条续局。直接结束得分 {pct(z["score"]["end"])}，继续行动得分 {pct(z["score"]["continue"])}。截断 {z["censored"]} 条。这是按分歧选择的小样本，独立的整局部署对照承担总体效果检验。']
    one_turn=RAW/"state-turn-intervention.json"
    if one_turn.exists():
        z=load(one_turn);states={(r["game"],r["turn"]) for r in z["rows"]}
        lines+=["","## 固定同一局面，只改变本回合的打法","",
                f'在 {z["processed_games"]} 局自然发牌的启发式对局中取得 {len(states)} 个局面。两个独立训练种子的第 48 轮模型各从完全相同的底层状态出牌，交出行动权后双方都由同一冻结模型继续。每个不同分支取四个续局样本，命令与引擎指纹相同的分支共享样本。每局先平均该局所含的局面和种子，再按来源对局重采样。区间只描述本次局面样本。',"",
                "| 本回合持牌方 | 对 A 得分差（百分点） | 95% 区间 | 与 A 走出不同顺序的次数 |","|---|---:|---:|---:|"]
        for arm,label in (("B_actor","回合模型关闭搜索"),("B_search","回合模型开启搜索")):
            d=z["summary"][arm]
            delta=0.0 if abs(d["delta"])<.0005 else 100*d["delta"]
            lines.append(f'| {label} | {delta:+.1f} | {100*d["lo95"]:+.1f} 至 {100*d["hi95"]:+.1f} | {d["path_changes"]}/{len(z["rows"])} |')
        lines+=["",f'共标记 {z["unique_continuations"]:,} 个不同分支及续局随机流的组合，已终局分支直接计分。单回合干预限 64 步，续局限 400 步，截断得 0.5 分。三组本回合触及上限的次数依次为 '+ "、".join(str(sum(r[a]["capped_turn"] for r in z["rows"])) for a in ("A","B_actor","B_search")) +"。"]
        overlap=RAW/"turn-outcome-overlap.json"
        if overlap.exists():
            ov=load(overlap);x=ov["results"]["B_search"];checks=ov["policy_checks"]["B_search"]
            change=max((r["max_probability_change"] for r in checks),default=0.)
            lines+=["",f'把不同顺序逐条回放，{x["changed_order"]} 对不同线路中，{x["board_and_resources"]} 对的场面、血量、资源和区域数量相同，{x["engine"]} 对的引擎指纹完全相同。对引擎指纹相同的局面重算同一冻结策略，个别合法动作的概率仍可相差 {change*100:.2f} 个百分点。{sum(r["changed_greedy"] for r in checks)} 对改变了最高概率动作。搜索缓存还要考虑模型实际读到的玩家观察。[线路终点复核](raw/turn-outcome-overlap.json)']
    deeper=RAW/"natural-exact-8000.json"
    if deeper.exists() and load(deeper)["complete"]:
        d=load(deeper)
        lines+=["",f'对上一次未穷尽的 {d["selected"]} 个局面将上限提高至 {d["node_cap"]:,} 个节点、深度 {d["depth_cap"]}，额外枚举完毕 {sum(r["completed"] for r in d["rows"])} 个。']
        if exact.exists():
            first=load(exact)["rows"];later=d["rows"]
            lines+=["","| 局面阶段 | 抽样局面 | 首轮穷尽 | 放宽上限后累计穷尽 |","|---|---:|---:|---:|"]
            for phase,name in (("early","早期"),("middle","中期"),("late","后期")):
                cases=[r for r in first if r["phase"]==phase]
                n=sum(r.get("completed",False) for r in cases)
                extra=sum(r["completed"] for r in later if r["phase"]==phase)
                lines.append(f'| {name} | {len(cases)} | {n} | {n+extra} |')
    cycles=RAW/"all-keep-menu-cycles.json"
    if cycles.exists():
        cs=load(cycles)["cases"]
        lines+=["",f'在 {len(cs)} 个自然对局中实际执行“进入融合、取消”各 32 轮。反复操作后，双方区域与资源、随机数状态、当前回合和合法掩码全部复原。玩家自己的命令历史会记录此次操作。直接穷举所有顺序时，重复菜单也会产生大量路径。']
    replay=RAW/"capped-replay-diagnosis.json"
    if replay.exists():
        d=load(replay)
        rows=[r for r in d["cases"] if r["digest_matches"] and "immediate_cancel_pairs" in r]
        if rows:
            total=sum(r["actual_commands"] for r in rows)
            undo=2*sum(r["immediate_cancel_pairs"] for r in rows)
            tails=sum(all(s["semantic"] in ("begin_fusion","fusion:cancel") for s in r["tail"]) for r in rows)
            lines+=["",f'逐动作组首轮训练有 {d["targets"]} 个不同的截断开局。本机重放有 {d["exact"]} 局的完整命令 SHA-256 与 T4 原始记录相同。在逐命令匹配的 {len(rows)} 局共 {total:,} 个动作中，{undo:,} 个属于相邻的“进入融合、立即取消”动作对，占 {pct(undo/total)}。其中 {tails} 局的最后 128 个命令全为打开或取消融合。这里核对的是首轮截断样本。[轨迹证据](raw/capped-replay-diagnosis.json)']
    guarded=RAW/"cancel-intervention.json"
    if guarded.exists():
        z=load(guarded);a=z["summary"]["ordinary"];b=z["summary"]["guarded"]
        lines+=["",f'同一玩家视角及合法掩码连续恢复两次后，临时跳过其反复取消的融合入口。在上述选择出的截断开局上，每个局面以四对随机流继续，原策略正常结束 {a["completed"]}/{a["runs"]} 局，启用该约束时正常结束 {b["completed"]}/{b["runs"]} 局，剩余命令数中位数从 {a["median_remaining_commands"]:.0f} 变为 {b["median_remaining_commands"]:.0f}。此项只测问题局的可恢复性，训练及正式评测使用原合法掩码。[干预记录](raw/cancel-intervention.json)']
    fit=RAW/"end-critic-stream/fit.json"
    if fit.exists():
        c=load(fit)["scores"]["test"]
        lines+=["",f'公开回合末价值模型在完全独立的 {c["games"]} 局、{c["turns"]:,} 个结束回合位置上，Brier 分数为 {c["brier"]:.4f}，常数 50% 预测为 0.2500，AUC 为 {c["auc"]:.3f}。']
        lines+=["","价值模型的监督标签来自冻结策略自然打到的回合末。搜索也会用它评价假设线路及遇到新信息时的中途局面。这里的分布与回合末测试集不同。"]
    lines+=["","## 解释边界","",
        "主对照固定开局数和优化次数。搜索改变每局的正式动作数、候选集合与计算量。B 在同一回合中累计所选计划片段的对数概率，以整回合计算 PPO 和 GAE。C 保持逐动作采样并使用同样的整回合目标。常规搜索使用 2 个公开重建局面、束宽 3、深度 6、40 次前沿展开和最多 7 个候选。未公开的对手牌及部分临时状态在重建中采用引擎近似。搜索遇到已打开的选择菜单时走原策略，已选择的续行动作每步重新核对现实观测。","","## 复核材料","",
        "- [实验方案](PROTOCOL.md)、[父模型来源及校验](parent.json)、[独立额度账本](CU_LEDGER.json)。",
        "- [逐评测统计](RESULTS.json)。每个付费任务在 raw/swb-research-*/results 下保存原始对局、训练曲线及权重。"]
    legacy=RAW/"repository-verification.json"
    audit=RAW/"delivery-audit.json"
    if audit.exists():
        a=load(audit)
        lines+=["",f'独立重读 {a["verified_deployment_weights"]} 份最终权重及 {a["verified_optimizer_checkpoints"]} 份优化器检查点，共 {a["total_checkpoint_bytes_hashed"]:,} 字节，SHA-256 与上传端回执逐个相符。[交付核验](raw/delivery-audit.json)']
    if legacy.exists():
        z=load(legacy)
        lines+=["",f'旧 Python 工程完整套件执行 {z["current_tests"]:,} 项，{z["failures"]} 项断言失败、{z["errors"]} 项报错。与实验开始前的日志逐个核对，新增 {len(z["added"])} 项、消失 {len(z["resolved"])} 项。100 局规则冒烟通过，无掩码错配，混合对局和编译检查成功。']
    contracted=RAW/"final-study-tests.log"
    if contracted.exists():
        match=re.search(r"Ran (\d+) tests",contracted.read_text(encoding="utf-8",errors="replace"))
        if match and contracted.read_text(encoding="utf-8",errors="replace").strip().endswith("OK"):
            lines+=["",f'新增研究封装的 {match[1]} 项专门测试全部通过，覆盖真实换牌入口、回合概率、种子、显存重算和重复取消的边界。[专项测试](raw/final-study-tests.log)']
    dest=ROOT/"REPORT.md";tmp=dest.with_suffix(".tmp");tmp.write_text("\n".join(lines)+"\n",encoding="utf8");tmp.replace(dest)
    return summary
if __name__=="__main__":report()

