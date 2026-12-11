"""Measure changes on exactly the same deals and physical seats across arena conditions."""
from collections import Counter, defaultdict
import json
import re
from pathlib import Path

from summarize import score

ROOT = Path(__file__).resolve().parent
TESTS = (
    ("冻结父模型，取消截断时的强制结束", "continuation_study/continued-parent", "continuation_study/original-parent"),
    ("固定初版 B 与 A 权重，仅替换 B 的搜索", "continuation_study/old-weights-new-search", "original/deployed"),
    ("固定部署方式，替换成重新训练的 B 权重", "continuation_study/continued-deployed", "continuation_study/old-weights-new-search"),
    ("双方逐动作，替换成重新训练的 B 权重", "continuation_study/continued-actors", "original/actors"),
    ("冻结父模型，策略及价值引导相对初版搜索", "guided_study/guided-parent", "continuation_study/original-parent"),
    ("冻结父模型，限额穷举相对取消强制结束", "exact_study/enumerated-parent", "continuation_study/continued-parent"),
    ("固定穷举模型与动作模型，将搜索预算从 192 提到 800 个节点", "exact_study/enumerated-800-deployed", "exact_study/enumerated-deployed"),
    ("新种子，双方由第 12 轮续训至第 48 轮，按训练方式部署", "longitudinal/deployed", "longitudinal/at12-deployed"),
    ("新种子，双方由第 12 轮续训至第 48 轮，两边都逐动作", "longitudinal/actors", "longitudinal/at12-actors"),
    ("第 48 轮，双方改为按各自策略分布采样", "longitudinal/sampled-deployed", "longitudinal/deployed"),
    ("同种子与开局，双方都使用最终胜负时整回合信用分配的相对变化", "longitudinal/mc-credit-v-action", "credit_control/credit-v-action"),
    ("同种子与开局，双方都使用最终胜负时继续规划版的相对变化", "longitudinal/mc-deployed", "continuation_study/continued-deployed"),
    ("相同战术搜索与对手，改用带战术搜索训练的权重", "tactical_hybrid/selective-deployed", "tactical_hybrid/fixed-A-gate"),
    ("相同权重，双方启用防止反复取消融合的决策约束", "retry_control/retry-old-weights", "continuation_study/continued-deployed"),
    ("双方保持相同防重复部署条件，改用对称重训的权重", "retry_control/retry-deployed", "retry_control/retry-old-weights"),
    *((f"独立开局和对手，{name}相对同种子动作策略", "guided_study/reserved-"+tag, "guided_study/reserved-action")
      for tag,name in (("turn-credit","按回合分配回报"),("tactical-only","仅斩杀时采用搜索"),("continue","截断后继续规划"),("exact","限额穷举"),("guided","策略及价值引导"))),
)

def load_trials():
    trials = defaultdict(dict)
    for path in sorted((ROOT/"raw").glob("swb-research-*/results/s*-eval-*/arena.json")):
        data = json.loads(path.read_bytes())
        if not data["complete"]:
            continue
        mode = json.loads((path.parents[2]/"contract.json").read_bytes())["mode"]
        seed, label = re.fullmatch(r"s(\d+)-eval-(.+)", path.parent.name).groups()
        if mode in ("paired_primary", "paired_replica"):
            mode = "original"
        key = mode+"/"+label
        if seed in trials[key]:
            raise ValueError(f"Duplicate arena for {seed} / {key}")
        rows = data["records"]
        by_seat = {(r["a"], r["b"], r["seed"], r["seat"]): r for r in rows}
        if len(by_seat) != len(rows):
            raise ValueError(f"Duplicate seat in {path}")
        trials[key][seed] = by_seat
    return trials

def outcome(row):
    if row["truncated"]:return "cut"
    v=score(row)
    return "win" if v==1 else "loss" if v==0 else "draw"

def sign_flip(groups):
    # Each board comprises two seats, scored 0, 0.5 or 1. Its change is in quarters.
    shifts=[int(round(4*v)) for group in groups for v in group.values() if v]
    counts={0:1}
    for shift in shifts:
        following=Counter()
        for total,n in counts.items():
            following[total+abs(shift)]+=n
            following[total-abs(shift)]+=n
        counts=following
    observed=abs(sum(shifts))
    p=sum(n for total,n in counts.items() if abs(total)>=observed)/(2**len(shifts))
    return len(shifts),p

def effects():
    from report import hierarchical
    trials = load_trials()
    results = []
    for name, first, second in TESTS:
        groups = []
        extremes = []
        deck_scores = defaultdict(list)
        transitions = Counter()
        for seed in sorted(trials[first].keys() & trials[second].keys(), key=int):
            a, b = trials[first][seed], trials[second][seed]
            if a.keys() != b.keys():
                raise ValueError(f"Different deal/seat panel in {first} vs {second} at {seed}")
            pairs = {}
            lower = upper = 0
            for key in a:
                if a[key]["opening"] != b[key]["opening"]:
                    raise ValueError("Opening or mask changed across conditions")
                deck_a,deck_b,_,seat=key
                agent_deck=deck_a if seat==0 else deck_b
                deck_scores[agent_deck].append(score(a[key])-score(b[key]))
                transitions[outcome(b[key])+"_to_"+outcome(a[key])]+=1
                if key[-1] != 0:
                    continue
                rs = [key[:-1]+(seat,) for seat in (0,1)]
                pairs[key[:-1]] = sum(score(a[k])-score(b[k]) for k in rs)/2
                for k in rs:
                    ca, cb = int(a[k]["truncated"]), int(b[k]["truncated"])
                    diff = score(a[k])-score(b[k])
                    lower += diff-.5*(ca+cb)
                    upper += diff+.5*(ca+cb)
            groups.append(pairs)
            extremes.append((lower/len(a),upper/len(a)))
        if groups:
            result = hierarchical(groups)
            result.update(name=name, first=first, second=second,
                          lower_if_censor_adversarial=sum(x[0] for x in extremes)/len(extremes),
                          upper_if_censor_adversarial=sum(x[1] for x in extremes)/len(extremes),
                          outcome_transitions=dict(transitions),
                          by_agent_deck={str(k):dict(games=len(v),change=sum(v)/len(v)) for k,v in sorted(deck_scores.items())})
            if "/reserved-" in first:
                result["nonzero_boards"],result["paired_sign_flip_p"]=sign_flip(groups)
            results.append(result)
    reserved=sorted((r for r in results if "paired_sign_flip_p" in r),key=lambda r:r["paired_sign_flip_p"])
    if len(reserved)==5 and len({(r["seeds"],r["pairs"]) for r in reserved})==1:
        adjusted=0
        for i,r in enumerate(reserved):
            adjusted=max(adjusted,r["paired_sign_flip_p"]*(len(reserved)-i))
            r["holm_five_reserved_p"]=min(1.,adjusted)
    return results

if __name__ == "__main__":
    print(json.dumps(effects(), indent=2, ensure_ascii=False))

