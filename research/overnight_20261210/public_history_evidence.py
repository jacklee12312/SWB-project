"""Aggregate public board stages, hidden-world tactical tests, and privileged-label controls."""
import json


def collect(raw):
    def get(name):return json.loads((raw/(name+".json")).read_bytes())
    data={}
    if (raw/"pov8-validation.json").exists():
        v=get("pov8-validation");old=get("babelon-memory");new=get("pov8-babelon");normal=get("pov8-babelon-constructed")
        data["board"]=dict(validation={k:v[k] for k in ("binding","python_passed","rust_passed","trainer_passed","coverage","games","decisions","hidden_pairs")},
            old_full_rival_same=not old["before_decision"]["1"]["full_view_differences"],new_diffs={p:x["v8_differences"] for p,x in new["before_decision"].items()},
            normal_cases=len(normal["cases"]),normal_rival_old_packed_same=sum(r["spectator_v7_same"] for r in normal["cases"]))
    if (raw/"babelon-observability.json").exists():data["exposure"]=get("babelon-observability")["runs"]
    if (raw/"oracle81-validation.json").exists():
        before=get("oracle-forecast-before");after=get("oracle81-draw-order");v=get("oracle81-validation")
        data["oracle"]=dict(before=before["slots_correct"],after=after["slots_correct"],total=after["slots_total"],games=after["native_departures"],
            python_passed=v["python_passed"],rust_passed=v["rust_passed"],paired_games=v["games"],trace_sha=get("oracle81-parity")["trajectory_sha256"])
    data["hidden"]={}
    for behavior in ("board","uniform"):
        for mode in ("opp_hand","own_draw"):
            name=f"hidden-lethals-{behavior}-{mode}";f=raw/(name+".json")
            if f.exists():
                result=get(name)
                if result["complete"]:data["hidden"][name]=result["summary"]
    f=raw/"topdeck-information-game.json"
    if f.exists():
        top=get("topdeck-information-game")
        if top["complete"]:data["topdeck"]=top["cases"]
    return data


def paragraphs(d):
    out=[]
    if "board" in d:
        b=d["board"];v=b["validation"]
        out.extend(["","### 巴别隆城的下次回合结束能力","",
            "这张护符按自身在场时已经发动的次数改变结算。依次为随机敌方随从受 2 点伤害、己方主战者回复 2、敌方主战者受 2 并破坏护符。通过策动弃牌可延长倒数。两张同名护符先后入场，分别延长较早或较晚的一张，再让另一张自然消失。较早的存活时，在下个回合结束可斩杀 2 血对手；较晚的存活时只会回复。原 v7 对手的整份历史已相同，行动者的 3,060 字节和 112 项遮罩在 40 次相同菜单操作后也完全一致。[官方卡面](https://shadowverse-wb.com/en/deck/cardslist/card/?card_id=10703210) · [原版两条轨迹](raw/babelon-memory.json)",
            f"v8 对两方的各五个场位增加公开形态入场时间和可从公开时钟确定的有限监听次数，并记录最近事件当时能够公开确定的来源位置。每个输入 3,172 字节，前 3,060 字节保留 v7 语义。跳进中盘时未亲历的入场无法计时，保留未知。两条轨迹在行动者输入仅有两个字节不同。原梦魇训练牌表只带一张城；把其中一张 10351110 换为第二张城后，{b['normal_cases']} 个合法正常开局全部复现下一次结束回合敌方 20→18 或仍为 20，两条轨迹的对手 v7 在其中 {b['normal_rival_old_packed_same']} 个开局相同。逐步核对了 Game 与 BatchEnv。独立 v8 通过 {v['rust_passed']} 个 Rust、{v['python_passed']} 个 Python、原 156 卡／270 场景／732 次执行、{v['hidden_pairs']:,} 对隐信息干预及 {v['games']:,} 局双入口。[逐步双入口](raw/pov8-babelon-constructed.json) · [新视角反例](raw/pov8-babelon.json) · [验收](raw/pov8-validation.json)"])
    if "exposure" in d:
        out.extend(["","从原始牌表正常开局，统计每种行为至少遇到过一次该阶段的局数。一次出现在右列，表示有城已触发两次且其拥有者选择结束回合。","",
            "| 原七套牌中的行为 | 完整游戏 | 牌组一方带城 | 在行动者场上见过第三段待发 | 在该阶段选择结束回合 |","|---|---:|---:|---:|---:|"])
        for name,r in d["exposure"].items():
            f=r["affected_games"];out.append(f"| {name} | {r['games']} | {f.get('either_deck_includes_city',0)} | {f.get('own_stage2_slot_decisions',0)} | {f.get('stage2_pass_chosen',0)} |")
        out.append("游戏内可能有其他效果先结算。这里计数机会，未估算这一字段带来的胜率增益。[逐局出现率](raw/babelon-observability.json)")
    if d["hidden"]:
        out.extend(["","### 一条斩杀线能覆盖多少隐藏世界","",
            "从七副合法构筑中找到的四步斩杀均先在发现它的原种子上验证。随后只交换洗牌前同一合法牌表的两张不同牌，沿相同种子和实际命令从头重放。保留行动者每个边界完整披露逐字节相同、轮到自己时合法掩码相同的实例。私密诊断保证对手手牌多重集或按固定结束回合探测到的未来己方抽牌实际变化。每个根最多保留三种不同结果。仲裁者使用私有标签验证干预；模型从未收到这些标签。","",
            "| 原行为、改变项 | 原根局面 | 找到非平凡替代的根 | 替代世界 | 原定行动序列取胜 | 有失效替代的根 |","|---|---:|---:|---:|---:|---:|"])
        for name,r in d["hidden"].items():
            out.append(f"| [{name.replace('hidden-lethals-','')}](raw/{name}.json) | {r['roots']} | {r['roots_with_variant']} | {r['variants']} | {r['wins']} | {r['failed_roots']} |")
        out.append("这组替代世界是按不同隐藏结果选出的见证，比例不能直接解释为对局中的胜率或后验概率。")
    if "topdeck" in d:
        out.extend(["","在原行动序列失效的正常开局，进一步求解有限信息博弈。玩家采取同一动作直到自己实际看到的后续披露不同，随后可以分支调整。每种未来抽牌保留一个能从开局达到的代表世界；权重取自身精确余牌中该身份的张数。这定义了一个有限先验，其他未枚举的牌序及真实对手策略不在此求解范围内。每个分支穷举四条非结束回合命令以内的合法行动。下表列出获胜权重。","",
            "| 原局种子 | 代表的余牌张数／全部 | 照原斩杀顺序 | 当时信息下最优 | 预先看穿各世界的上界 |","|---:|---:|---:|---:|---:|"])
        for r in d["topdeck"]:
            if r["eligible"]:out.append(f"| {r['seed']} | {r['weight_covered']}／{r['weight_total']} | {r['fixed_witness_winning_weight']} | {r['observation_policy_winning_weight']} | {r['clairvoyant_winning_weight']} |")
        out.append("其中一个米乌对龙族的局面，106 条既有命令、107 个信息边界全同。原路线中途抽到斯卡雷特可以斩杀；换一个可达牌序后，相同动作会摸到欧丝等其他牌。18 张余牌只有两张斯卡雷特。在每个身份一条代表续序的模型里，基于玩家真实信息的四步最佳胜率为 2/18。把这一根局面简单记作「必杀题」会高估可实现的能力。[每个信息集和动作的精确值](raw/topdeck-information-game.json) · [逐动作和卡面身份](raw/hidden-lethal-examples.json)")
    if "oracle" in d:
        q=d["oracle"];out.extend(["","### 特权评估标签的抽牌方向","",f"在 {q['games']} 个普通开局，分别用两席视角预报双方三张自然抽牌，并用之后实际发生的抽牌事件核对。旧特权缓冲区从牌堆前端读，规则实际从尾端抽，{q['total']:,} 个身份只有 {q['before']} 个碰巧相符。单独修订后 {q['after']:,}/{q['total']:,} 全部匹配，短牌堆补零也通过。今晚 PPO 的行动和价值均只使用本方可见张量，特权缓冲区用于原生 ABI 的工作空间。修订前后 {q['paired_games']:,} 局的行动和整个 v8 输入哈希一致。[旧预报](raw/oracle-forecast-before.json) · [实际抽牌核对](raw/oracle81-draw-order.json) · [独立回归](raw/oracle81-validation.json)"])
    return out
