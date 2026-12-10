"""Render current verified results at the top of the overnight report."""
from pathlib import Path


def section(lab,m):
    data=m["independent_evidence"]["information_evidence"];ex=m["decision_objectives_and_deployment"]
    lines=["## 先看结果",""]
    b=m["baseline"];meter=m["meter"]
    lines.append(f"- 账户从 {b['balance']:.3f} CU 到 {meter['balance']:.3f} CU，实扣 {m['actual_cu']:.3f} CU。最近账户读数为 {meter['active']} 个活动实例、{meter['rate']:.2f} CU/小时；准备、失败、训练、导出及评测均计算在内。[账户流水](CU_LEDGER.json)")
    matches=m["arena"]
    def find(tag):
        rows=[r for r in matches if Path(r["source"]).stem==tag]
        return rows[-1] if rows else None
    def estimate(r):
        lo,hi=r["paired_95_interval"];return f"{r['score']:.1%}（{r['games']} 局，95% 区间 {lo:.1%}–{hi:.1%}）"
    training=[x for x in m["learning_timeline"] if x["run"].endswith("/scale-learn")]
    if training:
        last=max(training,key=lambda x:x["total_model_exposure"])
        if last["total_model_exposure"]>=10000000:
            lines.append(f"- Small 的 7 层、宽 256、4 头实体 Transformer 共 6,204,930 参数，保留最近 24 个事件，完成 {last['total_model_exposure']:,} 个累计决策。T4 恢复阶段的完整 PPO 为 985.6 决策/秒、10.63 局/秒，账户实扣折合每百万新增决策 0.373 CU。环境执行只占该阶段约 2.5%，PPO 更新约占 74.9%。20,928,322 参数 Base 的 T4 FP16 短测为 460.8 决策/秒，稳态折合 0.796 CU/百万。[Small 权重与训练]({last['run']}/summary.json) · [Base 计时](raw/swb-research-1209-142453/results/base-fp16-128/summary.json) · [扣费口径](BENCHMARKS.json)")
            greedy=find("scale-10m-vs-parent");sample=find("deployment-small-10m-vs-1m-t1")
            if greedy or sample:
                clauses=[]
                if greedy:clauses.append("双方取最高分时 "+estimate(greedy))
                if sample:clauses.append("双方从策略分布采样时 "+estimate(sample))
                sources=" · ".join(f"[{label}]({row['source']})" for label,row in (("最高分",greedy),("采样",sample)) if row)
                lines.append("- 10M 对原 1M 父模型的换边得分为"+"，".join(clauses)+"。两个协议各自使用固定开局，独立训练种子的方差仍未估计。"+sources)
    studies=[("公开死亡记忆","memory-visible-vs-masked"),("场上位置，种子 113","order-113-visible-vs-masked"),("场上位置，种子 229","order-229-visible-vs-masked"),("领袖效果时限","leader-visible-vs-masked"),("牌表辅助头","belief-learned-vs-control")]
    artifact=ex.get("extensions",{}).get("artifacts",{})
    public=ex.get("extensions",{}).get("public_history",{})
    followup=ex.get("extensions",{}).get("learning_followup",{})
    decisions=followup.get("late_decisions",{})
    disclosures=decisions.get("disclosures",{})
    levels=disclosures.get("matched-scale-results",{}).get("results",{})
    if "6M" in levels:
        z=levels.get("8M",levels["6M"]);g=z["plans"]["greedy"];s=z["plans"]["sampled"]
        lines.append(f"- 两条实际训练路线在相同 {z['decisions_each']:,} 决策直接对战。6.20M 参数 Small 对 400,610 参数 Tiny 实体 Transformer 的得分，最高分选择为 {g['score']:.1%}（{g['ci'][0]:.1%}–{g['ci'][1]:.1%}），双边采样为 {s['score']:.1%}（{s['ci'][0]:.1%}–{s['ci'][1]:.1%}），各 224 局。两者训练批量、输入与精度有差异。[直接对战](raw/matched-scale-results.json)")
    if "pov9-validation" in disclosures:
        latest="pov91-validation" if "pov91-validation" in disclosures else "pov9-validation"
        q=disclosures[latest]
        lines.append(f"- 当前可复核的玩家视角以完整可见历史为规范。训练投影 v8 保留每个场上对象的公开阶段；可选 v9 加入双方确认后的换牌张数，共 3,174 字节。通过 {q['rust_passed']} 项 Rust、{q['python_passed']} 项原生 Python、{q['trainer_passed']} 项训练回归，156 张／270 场景／732 次卡牌执行，另含 {q['hidden_pairs']:,} 对隐藏世界和 {q['games']:,} 局／{q['decisions']:,} 步双入口一致性。10M 权重在较早冻结的 v4b 训练。[观测规格](OBSERVATION_SPEC.md) · [此次验收](raw/{latest}.json)")
    if "pov91-validation" in disclosures:
        lines.append("- 同一玩家视角下，旧观测还能通过一个阶段字节识别对手打开了秘密融合菜单，8/8 对可区分；修订后为 0/8。在同样的反例里，按引擎命令数截断历史仍会泄露对手进行了私密操作，必须按玩家实际收到的事件推进。[真实开局](raw/pov91-private-menu.json)")
    if followup.get("replication_board"):
        phrases=[]
        for name,z in sorted(followup["replication_board"].items()):
            phrases.append(f"[种子 {z['training_seed']}](raw/{name}.json) 从 {z['score_parent']:.1%} 到 {z['score_later']:.1%}")
        lines.append("- 从不同随机权重开始的 Small 在修订规则上独立训练 1,048,576 决策。对同一固定控场对手，每个检查点 224 局，"+"，".join(phrases)+"。")
    if "live82-validation" in disclosures:
        lines.append("- 搜索与界面的旧 live_view 会区分 593/1,240 对原本相同的玩家视角，以及 8/8 对秘密融合。修正后这两批降至 0/1,240 与 0/8。普通训练使用独立打包输入。[修订前](raw/live-export-history-before.json) · [修订后](raw/live-export-history-after.json) · [两类秘密融合](raw/live-export-after.json)")
    if "migration-10m-v9-qualification" in disclosures:
        lines.append("- 在原引擎，10M 检查点全部 512 个在途环境精确恢复。修订规则上只有 170 个最终输入完全相同，一次露莉亚死亡使原攻击槽失效。已验证新规则从相同的 10M 权重重新开局，经过 384 个真实决策后可在新规则上精确断点续训。[旧局迁移对照](raw/resume-10m-migration.json) · [新规则训练收据](raw/migration-10m-v9-qualification.json)")
    if "recurrent-rule-results" in disclosures:
        lines.append("- 在真实复苏(2)出牌机会，1,735 个留出样本的身份预测交叉熵，最近 24 事件 GRU 为 1.1511，整局公开死亡流 GRU 为 0.1403，公开计数无循环网络为 0.1402。游戏规则直接读取公开计数得到的 0.1063 等于该目标固有熵。[完整对照](raw/recurrent-rule-results.json)")
    if "clock-rehearsal-transfer" in disclosures:
        z=disclosures["clock-rehearsal-transfer"]["changes"]["visible"];p=disclosures["clock-rehearsal-results"]["summary"]["won"]["counts"]
        lines.append(f"- 在 768 个独立战术窗口里，加入普通局面策略约束后，阶段遮挡组完成 {p['masked']} 次当回合斩杀，可见组完成 {p['visible']} 次。各自用真实普通对局核查迁移；对固定控场，父模型 {z['score_parent']:.2%}，可见组 {z['score_later']:.2%}（差的 95% 区间 {100*z['paired_95'][0]:+.2f} 至 {100*z['paired_95'][1]:+.2f} 个百分点）。[战术](raw/clock-rehearsal-results.json) · [普通对局](raw/clock-rehearsal-transfer.json)")
    elif "board-clock-transfer" in decisions:
        z=decisions["board-clock-transfer"]["changes"]
        lines.append(f"- 学会专门残局也可能损害整局。把公开时钟读出应用到所有状态，对固定控场得分由 {z['visible']['score_parent']:.1%} 降至 {z['visible']['score_later']:.1%}；仅在场上有相应卡牌时启用，得分 {z['visible-gated']['score_later']:.1%}。父模型保留为部署基线。[专门残局](raw/board-clock-learned-decisions.json) · [448 局迁移验证](raw/board-clock-transfer.json)")
    if "topdeck" in public:
        lines.append("- 106 条既有命令完全相同的米乌实战中，原种子的四步斩杀依赖中途抽到斯卡雷特。将 18 张余牌按身份张数加权、每种身份取一条可达续序，玩家当时四步内最优只能赢 2/18。这类真正未知的下一抽应进入胜率标签，行动者只能读取自己掌握的信息。[逐世界及逐动作的精确值](raw/topdeck-information-game.json)")
    if "public-clock-out-of-sample" in decisions:
        q=decisions["public-clock-out-of-sample"];scores=q["scores"]
        lines.append(f"- 公开阶段还能改变取胜打法。在巴别隆城与奏绝的独唱的配对残局，冻结四步规划器后每种观测执行 {q['trials_per_policy']:,} 个新随机分支，本回合斩杀率 v7 为 {scores['v7']:.2%}，v8 为 {scores['v8']:.2%}。这是特定残局里的决策价值，原七套牌自然轨迹中该阶段很少出现。[全合法首着](raw/public-clock-all-actions.json) · [留出随机流](raw/public-clock-out-of-sample.json) · [自然出现率](raw/babelon-observability.json)")
    if "rules" in artifact:
        lines.append("- 创造物融合原先会跳过一份必需材料，6 个原始牌表的正常起手均已复现和修正。v7 给每张己方手牌保存当前形态亲自投入的材料；在两张同名 α 的战术中，旧输入无法识别哪张能在本回合斩杀。[规则修复](raw/rules65-validation.json) · [四条实际续着](raw/rules65-payoff.json)")
    if "redraw-response-results" in disclosures:
        z=disclosures["redraw-response-results"]
        lines.append(f"- 换牌张数帮助推测对手留了什么。即便对手特意只留低费随从，实际早期选牌后打到终局，可见组对遮挡组的得分差仍为 {100*z['delta']:+.2f} 个百分点（95% 区间 {100*z['paired_95'][0]:+.2f} 至 {100*z['paired_95'][1]:+.2f}）。[手牌预测](raw/redraw-count-prediction.json) · [终局对照](raw/redraw-response-results.json)")
    completed=[(label,r) for label,name in studies if (r:=find(name)) and r["games"]>=448]
    if completed:
        lines.append("");lines.append("| 相同经验量的正式对照 | 可见或学习组对控制组的直接换边得分 |");lines.append("|---|---:|")
        for label,row in completed:lines.append(f"| [{label}]({row['source']}) | {estimate(row)} |")
    if (lab/"observation-results.png").is_file():
        lines+=["","![公开历史的规则预测、定向斩杀和普通终局三个留出检验](observation-results.png)"]
    return lines+[""]


def scaling(m):
    base=next((r for r in m["transformer_runs"] if r["name"]=="scale-learn" and r.get("session","")=="swb-research-1209-170728"),None)
    billing=next((x for x in m["billing_per_durable_million"] if x["mode"]=="scale_small_resume"),None)
    if not base or not billing:return []
    speed=base["full_ppo_decisions_per_s"];price=billing["cu_per_million"];t=base["timed"]
    fraction=t["learner_multi_action_decisions"]/t["decisions"]
    out=["","### 用已测 T4 规划后续规模","",
         f"以恢复阶段 {speed:.1f} 个完整 PPO 环境决策/秒和该分配实扣 {price:.3f} CU/百万新增决策估算。实测 {t['decisions']:,} 个环境决策里，当前学习策略有多个合法动作可选的环节占 {fraction:.1%}；折算每百万此类学习机会约 {price/fraction:.3f} CU。这里只外推同一硬件与训练配置的时间、费用和机会数。[稳态更新明细]({base['source']}) · [分配实际账单]({billing['source']})","",
         "| 后续安排 | 新增环境决策 | 预计单 T4 训练时数 | 按实扣折算的 CU |","|---|---:|---:|---:|"]
    for name,steps in (("三个独立训练种子，各 10M",30000000),("由 10,002,432 接着训练至 100M",100000000-10002432),("由 10,002,432 接着训练至 1B",1000000000-10002432)):
        out.append(f"| {name} | {steps:,} | {steps/speed/3600:.1f} | {steps*price/1e6:.1f} |")
    return out+["","这些是排期估计；新的规则、观测、显式历史长度、对手池和评估频率都可能改变实际成本。恢复阶段仅覆盖一段 T4 工作负载。未来研究应先比较独立训练种子与留出对手上的能力增量，再决定是否继续增加决策数。"]
