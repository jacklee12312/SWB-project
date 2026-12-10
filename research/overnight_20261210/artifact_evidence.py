"""Collect the rules and information checks separately from learning outcomes."""
import json


def evidence(raw):
    def get(name):return json.loads((raw/(name+".json")).read_bytes())
    data={}
    if (raw/"card-contact-census.json").exists():
        c=get("card-contact-census")
        data["contact"]=dict(games=sum(r["games"] for r in c["trace"].values()),
            commands=sum(r["commands"] for r in c["trace"].values()),summary=c["summary"])
    if (raw/"rules65-validation.json").exists():
        v=get("rules65-validation");before=get("artifact-stages-before")
        data["rules"]={k:v[k] for k in ("binding","python_passed","rust_passed","trainer_passed","coverage","hidden_pairs","games","decisions","ordinary_witnesses","directed_cases")}
        data["rules"]["failures"]=[dict(name=c["name"],expected=c["points"][-1]["expected"],actual=c["points"][-1]["actual"]) for c in before["cases"] if not c["passed"]]
    if (raw/"rules65-three-isaac.json").exists():data["positive"]=len(get("rules65-three-isaac")["cases"])
    for name in ("pov7-validation","pov7-memory","recipe-readout","recipe-policy-qualification","artifact-trace-shift","recipe-observability"):
        if (raw/(name+".json")).exists():data[name]=get(name)
    return data


def paragraphs(d):
    lines=["","### 创造物从投入材料到本回合取胜",""]
    if "contact" in d:
        c=d["contact"];lines.append(f"七套牌的均匀合法策略、固定场面策略与冻结 Small 4M 各完成 392 局，共 {c['games']:,} 局、{c['commands']:,} 个命令。每种策略都抽到并实际打出全部 98 个初始身份。34 个静态列出的额外身份中合计见到 33 个，唯一缺项为卓越创造物 Ω。接触一张牌只能定位测试缺口，单次打出无法验证其所有效果。[逐牌、逐策略接触记录](raw/card-contact-census.json)")
    if "rules" in d:
        r=d["rules"];lines+=["",f"顺着 Ω 的缺项回查融合链，12 条定向路径中有 5 条在旧版结算错误。投入未来或过往核心的 1 费材料被再次计入下一形态的费用。攻击创造物变成 α 后，旧材料还会代替 β 或 γ。融合材料账本现保留完整来源，判断配方时从上次变身后的第一份材料开始。[卡面配方](https://game8.jp/shadowverse-beyond/698843) · [旧版实测](raw/artifact-stages-before.json) · [修复后 12 条路径](raw/rules65-stages.json)",
            "",f"原始米乌与龙族牌表、相同种子和命令，在 {r['ordinary_witnesses']} 个合作构造的正常开局里，投入 γ、从未投入 β 的 α 原先全部变成 Ω，修后全部保留 α。Game 和 BatchEnv 在每一步给出相同视角、遮罩、行动方和奖励。回归含 {r['rust_passed']} 个 Rust 测试、{r['python_passed']} 个原生 Python 测试、156 张卡／270 场景／732 次执行、{r['hidden_pairs']:,} 对隐信息干预和 {r['games']:,} 局双入口回放。[原牌表与全部命令](raw/artifact-constructed-before.json) · [修复后逐局结果](raw/rules65-unchanged-decks.json) · [验收清单](raw/rules65-validation.json)"]
    if "positive" in d:
        lines+=["",f"正对照只把米乌牌表的一张愚劣的兵器换成第三张艾萨克，保留合法的 40 张构筑。用三张攻击创造物分别制造 α、β、γ，再让 α 同时融合 β、γ，在 {d['positive']} 个正常起手中全部得到 Ω。此处用牌和对手均为定向策略，无法据此估计天梯发生率。[合法起手至 Ω 的双入口轨迹](raw/rules65-three-isaac.json)"]
    if "pov7-validation" in d:
        m=d["pov7-memory"];p=m["predecision"];v=d["pov7-validation"]
        lines+=["",f"给两张同名 α 各投入 β 和 γ，交换对应关系后，经过 40 次共同菜单操作和两个回合，双方手牌布局、112 项遮罩和原 2,988 字节完全相同。给其中一张再投入一张 β，若此前吃过 γ，就能当回合打出 Ω 并疾驰斩杀 10 血对手。若此前吃过 β，则仍为 α。等概率两种世界，在这两个约定方案中，旧输入的最高得分为 50%，记得对应关系可达 100%。这是对固定战术的上界，未求解整局纳什策略。[四条真实续着与胜负](raw/pov7-memory.json)",
            "",f"v7 增加 72 字节。9 个己方手牌槽分别编码当前形态亲自投入的张数、印刷总费、不同身份数和规则命名材料位图。反例仅在偏移 {p['different_v7_bytes']} 出现差异，v6 前缀仍逐字节相同。复制敌方手牌不会透露对方原来投入的私密材料。v7 已通过 {v['python_passed']} 个原生 Python 测试、{v['hidden_pairs']:,} 对隐藏世界及 {v['games']:,} 局双入口对照。[v7 验收](raw/pov7-validation.json)"]
    if "recipe-readout" in d:
        s=d["recipe-readout"];n=s["matches"]["heldout_pairs"];r=s["results"]
        lines+=["",f"冻结 10M Small，只训练同样大小的 693 参数候选读出。用 {s['matches']['development_pairs']} 对战术训练后，独立 {n} 对中可见组 {r['visible']['after']['correct']}/{2*n}，屏蔽组 {r['masked']['after']['correct']}/{2*n}。每个世界都执行两条真实后续命令直到斩杀或交回合。验证集合改变手牌顺序、保留材料身份、填充牌、对手血量及经过的历史长度。[冻结模型与验证数据摘要](raw/recipe-readout.json)"]
    if "recipe-observability" in d:
        rr=d["recipe-observability"];total=sum(z["counts"].get("alpha_with_progress",0) for z in rr["runs"].values())
        lines+=["",f"上述融合身份记忆在现有策略分布中罕见。目前对 {rr['sample_games']:,} 局、{rr['sample_commands']:,} 个决策逐一检查，行动者持有已经投入当前形态材料的 α 共 {total} 个决策；定向战术收益和整局训练价值应分别衡量。[逐策略出现率](raw/recipe-observability.json)"]
    if "artifact-trace-shift" in d:
        s=d["artifact-trace-shift"]
        lines+=["",f"将历史 Small 4M 的 {s['archived_sampled_games']} 局逐局重新切分，在相同命令前缀上对比 r64 与 r65，编码、合法性、融合结果或终局出现差异的有 {s['changed_episodes']} 局。遇到历史命令失效就在该局停下，下局重新从种子开始。均匀策略的 {s['paired_uniform_games']:,} 局验收轨迹在修复前后的完整输入及动作哈希{'一致' if s['paired_uniform_same_input_action_digest'] else '不同'}。[逐版本摘要](raw/artifact-trace-shift.json)"]
    return lines
