"""Build the benchmark manifest and Chinese research report from collected evidence."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone,timedelta
import json
from pathlib import Path
import re
import statistics
from report_evidence import collect, paragraphs
from paired_progress import collect_progress, progress_table
from learning_report import timeline, overview, end_to_end_costs, transfer_results, transfer_overview, critic_results, critic_overview

LAB=Path(__file__).resolve().parent
RAW=LAB/"raw"
def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))
def short(p):
    return p.relative_to(LAB).as_posix()
def write(p,s):
    tmp=p.with_suffix(p.suffix+".writing");tmp.write_text(s,encoding="utf8");tmp.replace(p)
def median(rows,k):
    vals=[r[k] for r in rows if r.get(k) is not None]
    return statistics.median(vals) if vals else None
def local_time():
    return datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
def assemble(final):
    ledger=read(LAB/"CU_LEDGER.json");baseline=ledger["events"][0]["account"]
    latest=ledger["events"][-1]["account"]
    names={};results=[]
    for folder in sorted(RAW.glob("swb-research-*")):
        if not (folder/"contract.json").exists():continue
        events=[]
        for file in folder.glob("*.jsonl"):
            for line in file.read_text().splitlines():
                try:events.append(json.loads(line))
                except ValueError:continue
        events.sort(key=lambda x:x["utc"])
        allocations=[e["account"] for e in events if e["stage"]=="allocated"]
        readings=[e["account"] for e in events if "account" in e]
        if readings and datetime.fromisoformat(readings[-1]["utc"])>datetime.fromisoformat(latest["utc"]):latest=readings[-1]
        release=next((x for x in ledger["events"] if x.get("session")==folder.name and x["phase"]=="released"),{})
        contract=read(folder/"contract.json")
        names[folder.name]=dict(mode=contract.get("mode","pilot"),rate=allocations[0]["rate"] if allocations else None,delta=release.get("delta"),
             files=short(folder),restorable_checkpoints=sum(x["stage"]=="restorable_checkpoint" for x in events))
    for path in sorted(RAW.rglob("summary.json")):
        if (path.parent/"run.json").exists():
            run=read(path.parent/"run.json");s=read(path)
            if "timed" not in s:continue
            hardware=run.get("hardware",run["device"])
            session=next((k for k in names if k in path.parts),None);rate=names[session]["rate"] if session else None
            tl=path.parent/"telemetry.json";points=read(tl) if tl.exists() else []
            item=dict(name=path.parent.name,source=short(path),timing_scope="sum of measured PPO updates excluding warmup and checkpoint I/O",
                  session=session,hardware=hardware,config=run["config"],**s,
                  median_gpu_pct=median(points,"utilization"),median_cpu_pct=median(points,"process_cpu_percent"),samples=len(points),
                  rate_cu_per_h=rate,steady_state_cu_per_million=(rate*1e6/(3600*s["full_ppo_decisions_per_s"])) if rate else None)
            results.append(item)
    evals=[]
    for p in list(RAW.glob("*.json"))+list(RAW.glob("swb-research-*/results/*.json")):
        j=read(p)
        if isinstance(j,dict) and "paired_scenarios" in j:
            item={k:v for k,v in j.items() if k!="cases"}|{"source":short(p)}
            if item["score"] in (0,1):
                n=item["paired_scenarios"]
                lower=.05**(1/n)
                item["extreme_one_sided_95"]=[lower,1.] if item["score"]==1 else [0.,1-lower]
            evals.append(item)
    original=read(RAW/"mlp-local-seed41.json")
    unit=(RAW/"legacy-unittest-with-deps.log")
    legacy=(RAW/"legacy-unittest.log").read_text(encoding="utf8",errors="replace")
    def answers(t):
        return [x.group(1) for x in re.finditer(r"^(Ran [\d,]+ tests in [^\n]+|FAILED \([^\n]+\)|OK(?: \([^\n]+\))?)$",t,re.M)]
    legacy2=answers(unit.read_text(encoding="utf8",errors="replace")) if unit.exists() else []
    manifest=dict(as_of_beijing=local_time(),old_mlp=original,transformer_runs=results,arena=evals,billing=names,
         meter=latest,baseline=baseline,actual_cu=baseline["balance"]-latest["balance"],legacy_suite=answers(legacy),
         legacy_with_optional_deps=legacy2)
    recheck=RAW/"root-closeout-unittest.log"
    if recheck.exists():
        latest_suite=recheck.read_text(encoding="utf8",errors="replace")
        old_suite=unit.read_text(encoding="utf8",errors="replace") if unit.exists() else ""
        failed=lambda t:set(re.findall(r"^(?:FAIL|ERROR): (.+)$",t,re.M))
        if len(answers(latest_suite))>=2:
            manifest["legacy_closeout"]=dict(summary=answers(latest_suite),failing_tests=sorted(failed(latest_suite)),
                same_failing_tests_as_previous=failed(latest_suite)==failed(old_suite),source=short(recheck))
    research_suite=RAW/"research-closeout-suite.log"
    if research_suite.exists():
        manifest["research_closeout_suite"]=answers(research_suite.read_text(encoding="utf8",errors="replace"))
    manifest["independent_evidence"]=collect(LAB)
    manifest["learning_timeline"]=timeline(LAB)
    manifest["heldout_deck"]=transfer_results(LAB)
    manifest["critic_evaluations"]=critic_results(LAB)
    manifest["paired_progress"]=collect_progress(LAB)
    import outcome_evidence
    manifest["decision_objectives_and_deployment"]=outcome_evidence.collect(LAB)
    manifest["billing_per_durable_million"]=end_to_end_costs(LAB,names,baseline)
    write(LAB/"BENCHMARKS.json",json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    if final and (latest["active"] or latest["rate"] or not any(e["phase"].startswith("final") for e in ledger["events"])):
        raise RuntimeError("Final report requires an independent idle account reading")
    lines=["# SWB 自主强化学习研究报告","",("最终核查" if final else "阶段快照")+"，北京时间 "+local_time()+"。","",
        "## 1. 已完成的工程","",
        "在独立研究分支中实现了玩家视角原型、无 GRU 的实体 Actor–Critic、双座位 PPO、历史对手和冻结评估。运行时将对手私有手牌与未抽牌序隔离，检查点可恢复模型、优化器、随机数、历史对手分配与在途牌局。核心差异有对应版本的 engine/ 补丁，原始记录在 raw/。","",
        "## 2. 新发现的问题","",
        "斯卡雷特的同名与多名入场历史会在旧观测上混叠，但实际结算造成不同伤害。旧版超过 40 张的牌堆在排序前截断，未知位置可能影响输入。进一步对整批消失构造了两组牌序，第一版研究观测还会输出被消失卡牌的物理遍历次序。反例见 raw/deck-order-pre.json。","",
        "恢复训练时，重建冻结网络会推进 CPU 随机数状态。修正顺序后，连续与断点 CPU 对照的最终权重最大差为 0，环境摘要、优化步数和 RNG 相同。见 raw/resume-equality.json。","",
        "## 3. 对已有假设的检验","",
        "旧 403,425 参数 MLP 在本机此次短测为 %.1f 决策/秒，原有六种子中位数为 7,170.2。历史 Python 模型约 157.88 的计数包含单学习方决策，旧 T4 的 21,820.88 来自轻模型完整 PPO 短测。架构、视角、并行和采样定义均有差异。"%original["decisions_per_second"],"",
        "## 4. Observation","",
        "第一层建模玩家能够接收的有序信息，第二层编码为固定宽度的投影。七副牌的 98 种初始牌在展开监听器、模式与命名领袖效果后，可静态追踪到 132 种。初扫 125 种漏掉了七种显式关联卡。沉溺的实验体在第四与第五次既有入场后打出，旧输入相同，实际入场分别成为 2/2 与 5/5。v4b 保留旧查询编号并新增监听器查询。牌堆知识按披露事件递推，196 局、23,800 次定向检查与审计真值一致。规则级充分性与官方客户端披露仍有待覆盖。详见 OBSERVATION_SPEC.md。","",
        "| 两个局面的关系 | 实际例子 | 对学习器的要求 |","|---|---|---|",
        "| 玩家收到的完整公开和私有信息相同 | 在 50,000 个正常开局中，1,969 组相同的巫师信息里出现了对手有佐伊和没有佐伊两种结果 | 用条件概率表达未知手牌。[开局样本](raw/opening-info-50k.json) |",
        "| 玩家可区分，训练投影相同 | 旧公开死亡被截断，混沌诅咒的当回合斩杀值变化；佐伊的免疫到期与否也曾产生完整 v5 碰撞 | 对规则需要读取的公开事实维护可递推统计。[复苏](raw/value-collision.json) · [免疫](raw/zoe-v6-constructed.json) |",
        "| 训练输入可区分，网络把两者合并 | 两个谢幕曲随从交换顺序，手里留下不同牌，原网络的全局价值和相关动作分数对位置交换保持不变 | 把影响结算的场上次序交给实体表示。[置换实验](raw/board-order-frozen.json) |","",
        "## 5. 模型","",
        "Tiny 为 400,610 参数，宽 96、两层四头。Small 为 6,204,930 参数，宽 256、七层四头。Base 为 20,928,322 参数，宽 448、八层七头。每个候选动作按来源、目标、类别与当前玩家上下文评分；共享价值头只看玩家信息。训练基线最多读 24 个显式事件。","",
        "## 6. 吞吐与策略能力","",
        "| 运行及原始记录 | 参数 | 完整决策/s | Rollout 决策/s | 局/s | 优化步/s | 计时决策 | 稳态 CU/百万 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        if r["name"].startswith("resume") or "smoke" in r["name"]:continue
        cu=f"{r['steady_state_cu_per_million']:.3f}" if r["steady_state_cu_per_million"] is not None else "本地"
        lines.append(f"| [{r['name']}]({r['source']}) | {r['parameters']:,} | {r['full_ppo_decisions_per_s']:.1f} | {r['rollout_decisions_per_s']:.1f} | {r['episodes_per_s']:.2f} | {r['optimizer_steps_per_s']:.2f} | {r['timed']['decisions']:,} | {cu} |")
    lines+=["","冻结评估按牌组与种子换边。得分按胜 1、和局或截局 0.5、负 0 计算。区间是该训练种子内按牌组分层的成对重抽样。","",
      "| 原始评估 | 胜/和或截/负 | 得分 | 95% 配对区间 | 战术 |","|---|---:|---:|---|---:|"]
    for r in sorted(evals,key=lambda i:i["source"]):
        if "smoke" in r["source"] or Path(r["source"]).stem.startswith(("behavior-","tournament-","leader-integrated-cross-version")):continue
        ci=r["paired_95_interval"];ci="–".join(f"{v:.1%}" for v in ci) if ci else "未估计"
        if "extreme_one_sided_95" in r:
            lo,hi=r["extreme_one_sided_95"];ci=f"{lo:.1%}–{hi:.1%}（单侧）"
        tactical=r["tactical"]
        lines.append(f"| [{Path(r['source']).stem}]({r['source']}) | {r['wins']}/{r['draws_or_truncations']}/{r['losses']} | {r['score']:.1%} | {ci} | {sum(x['correct'] for x in tactical)}/{len(tactical)} |")
    if (LAB/"research-results.png").exists():
        lines += ["","![冻结残局完成率与 T4 的完整 PPO 吞吐](research-results.png)"]
    instrumented=[r for r in results if "learner_multi_action_decisions" in r["timed"]]
    if instrumented:
        lines+=["","### 有多个合法候选的学习方决策","",
                "每个环境行动都推进游戏。仅有一个合法动作时，掩码后的策略概率为 1，该步的策略梯度为零，仍可产生价值训练样本。下表只对新增计数器的运行给出精确分母。多个合法编号也可能通向等价结果。","",
                "| 运行 | 总决策 | 多候选 | 强制结束回合 | 强制其他动作 | 学习方多候选 | 学习方多候选/s |","|---|---:|---:|---:|---:|---:|---:|"]
        for row in instrumented:
            count=row["timed"]
            lines.append(f"| [{row['name']}]({row['source']}) | {count['decisions']:,} | {count['multi_action_decisions']:,} | {count['forced_end_turns']:,} | {count['forced_other_actions']:,} | {count['learner_multi_action_decisions']:,} | {count['learner_multi_action_decisions']/count['seconds']:,.1f} |")
    if (LAB/"learning-curves.png").exists():
        lines+=["","![相同保留机会上的扩展训练学习曲线](learning-curves.png)"]
    lines.extend(overview(LAB,manifest))
    lines.extend(progress_table(manifest["paired_progress"]))
    lines.extend(transfer_overview(manifest["heldout_deck"]))
    lines.extend(critic_overview(manifest["critic_evaluations"]))
    lines.extend(outcome_evidence.paragraphs(manifest["decision_objectives_and_deployment"]))
    lines.extend(paragraphs(manifest["independent_evidence"]))
    lines+=["","## 7. Colab 实际费用","",
        f"起始余额 {baseline['balance']:.6f} CU，最新账户读数 {latest['balance']:.6f} CU，余额差 {manifest['actual_cu']:.6f} CU。读数时有 {latest['active']} 个活动实例，合计费率 {latest['rate']:.2f} CU/小时。核对时间 {latest['utc']}。账户实扣包含准备、失败尝试和传输，逐项见 CU_LEDGER.json 与各次分配目录中的计量记录。","",
        "## 8. 当前瓶颈",""]
    billing_table=["","| 分配与收据 | 实验 | 账户实测 CU/h | 释放时余额差 CU |","|---|---|---:|---:|"]
    for session,entry in names.items():
        delta="待释放" if entry["delta"] is None else f"{entry['delta']:.6f}"
        rate="未单独采到" if entry["rate"] is None else f"{entry['rate']:.2f}"
        billing_table.append(f"| [{session}]({entry['files']}/contract.json) | {entry['mode']} | {rate} | {delta} |")
    if len(billing_table)>3:
        location=lines.index("## 8. 当前瓶颈")
        lines[location:location]=billing_table+[""]
    effective=manifest["billing_per_durable_million"]
    if effective:
        location=lines.index("## 8. 当前瓶颈")
        detail=["","按可恢复训练经验分摊账户实扣。这里计入分配期间的准备、失败或重算、导出及评估，和短测表里的稳态估算分别列示。","","| 账期范围 | 账户实扣 CU | 新增可恢复训练决策 | 实扣 CU/百万 |","|---|---:|---:|---:|"]
        for z in effective:
            detail.append(f"| [{z['mode']}]({z['source']})，{z['scope']} | {z['account_cu']:.4f} | {z['durable_new_decisions']:,} | {z['cu_per_million']:.3f} |")
        lines[location:location]=detail+[""]
    candidates=[r for r in results if r.get("session") and r["name"]=="small-128"]
    if candidates:
        t=candidates[0]["timed"]
        lines.append(f"T4 Small 的 128 环境测试中，PPO 更新占计时墙钟 {t['update_s']/t['seconds']:.1%}，环境步进占 {t['env_s']/t['seconds']:.1%}。推理、采样、传输及同步在正常训练中合并计时。独立分段测量使用强制同步，不能直接替代正常吞吐。")
    runs_by_name={r["name"]:r for r in results if r.get("session")}
    if all(k in runs_by_name for k in ("small-128","small-fp16-128","small-fp16-512","small-fp16-1024")):
        bf,fp,mid,large=[runs_by_name[k] for k in ("small-128","small-fp16-128","small-fp16-512","small-fp16-1024")]
        lines+=["",f"同为 128 环境和 128 minibatch，T4 Small 的原生 FP16 为 {fp['full_ppo_decisions_per_s']:.1f} 决策/秒，是软件支持 BF16 的 {fp['full_ppo_decisions_per_s']/bf['full_ppo_decisions_per_s']:.2f} 倍。512 环境、512 minibatch 录得 {mid['full_ppo_decisions_per_s']:.1f}；环境数增至 1,024 后为 {large['full_ppo_decisions_per_s']:.1f}。这四组均为短测，优化步频和学习结果另计。"]
    probe=manifest["independent_evidence"]["synchronized_timings"]
    if probe:
        diag=probe[-1];means=diag["evidence"]["mean_ms"]
        lines+=["",f"独立逐段同步测量中，每批上传观测与掩码 {means['upload_observation_and_mask']['wall_ms']:.3f} ms，模型前向 {means['model_forward']['wall_ms']:.3f} ms，掩码采样 {means['legal_mask_and_sample']['wall_ms']:.3f} ms，传回动作 {means['download_action']['wall_ms']:.3f} ms，CPU 环境 {means['environment']['wall_ms']:.3f} ms。各段强制同步，用来定位开销。[设备事件与主机计时]({diag['source']})"]
    selected=[r for r in results if r["name"] in ("tiny-1m-local","small-128","base-128","small-fp16-128","small-fp16-128-fused","base-fp16-128")]
    if selected:
        lines+=["","资源读数是每秒采样的中位数。CPU 为进程占用，100% 约相当于一个逻辑核心；显存列为张量分配峰值。","","| 运行 | GPU 利用率 | CPU 进程利用率 | 峰值显存 GiB | 推理、采样与同步占比 | PPO 更新占比 |","|---|---:|---:|---:|---:|---:|"]
        for r in selected:
            t=r["timed"];gpu=r["median_gpu_pct"];cpu=r["median_cpu_pct"];peak=r["peak_allocated_bytes"]
            gp="缺测" if gpu is None else f"{gpu:.0f}%";cp="缺测" if cpu is None else f"{cpu:.0f}%";mem="缺测" if peak is None else f"{peak/(1024**3):.2f}"
            lines.append(f"| [{r['name']}]({r['source']}) | {gp} | {cp} | {mem} | {t['policy_sample_transfer_sync_s']/t['seconds']:.1%} | {t['update_s']/t['seconds']:.1%} |")
    lines+=["","## 9. 后续优先级","",
        "把公开规则状态、未知手牌的信念以及会改变结算的场上顺序分别纳入训练合同。比较等经验量的冻结对手得分、战术和职业外推，再按实际 CU 选择规模。下一阶段的操作和通过条件见 [NEXT_STEPS.md](NEXT_STEPS.md)。","",
        "## 10. 仍未解决的问题","",
        "当前模型历史有截断，第一层的事件种类和官方展示约定仍有覆盖边界。泛化证据限于训练的七副牌、一副留出主教、有限训练种子和固定对手。240 个补充残局共享 12 个模板，反例也依赖特定互动。Apple Silicon 已在 Windows 交叉生成含 PyO3/NumPy 的 ARM64 Rust 库并核查 258 个 Mach-O 可重定位目标。最终扩展链接、原生导入、MPS 算子和 M5 Max 端到端吞吐仍需真机。[交叉编译收据](raw/apple-arm64-object.json)","",
        "旧 Python 工程完整套件首轮结果为 "+"，".join(manifest["legacy_suite"])+"。依赖重测结果为 "+("，".join(legacy2) if legacy2 else "尚在收集")+"。原始错误在 raw/legacy-unittest*.log。该套件与原生引擎验收单独统计。",""]
    from executive_results import section,scaling
    route=lines.index("## 9. 后续优先级")
    lines[route+3:route+3]=scaling(manifest)
    lines[4:4]=section(LAB,manifest)
    if "legacy_closeout" in manifest:
        latest_suite=manifest["legacy_closeout"];ar="相同" if latest_suite["same_failing_tests_as_previous"] else "有变化"
        lines.extend(["",f"收尾时重跑根项目：{'；'.join(latest_suite['summary'])}。与前次含可选依赖的重跑比较，{len(latest_suite['failing_tests'])} 个未通过项的身份{ar}。根项目编译、1,000 局随机对战和混合对战完成。研究目录的完整测试另计为 {'，'.join(manifest.get('research_closeout_suite',[]))}。[根项目](raw/root-closeout-unittest.log) · [研究目录](raw/research-closeout-suite.log) · [随机对战](raw/root-closeout-selfplay1000.log) · [混合对战](raw/root-closeout-mixed-match.log)"])
    historical=manifest["decision_objectives_and_deployment"].get("legacy-frozen-diagnosis")
    if historical:
        lines.extend(["","在隔离目录用 Git 记录的原始 LF 文件、同一提交历史和独立临时索引重跑上述 18 项，17 项仍红，另 1 项因为缺少模拟器素材而跳过。历史报告的规则摘要与其自身提交的 119 份规则文件在 LF、CRLF 两种写法下都不匹配。此次复核也确认缺少冻结的 500k 二进制权重。原报告与历史权重均保留原样。[隔离复核](raw/legacy-frozen-diagnosis.json) · [三个提交的规则字节](raw/legacy-rulehash-provenance.json)"])
    write(LAB/"FINAL_REPORT.md","\n".join(lines))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--final",action="store_true");assemble(p.parse_args().final)
