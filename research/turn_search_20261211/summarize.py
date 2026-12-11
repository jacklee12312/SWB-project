"""Pair by deck, chance seed, and swapped seat. Preserve draws and censored runs."""
from collections import defaultdict
import json
import math
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
def score(r):
    return .5 if r["winner"] not in (0,1) else float(r["winner"]==r["seat"])

def paired(records):
    pairs=defaultdict(dict)
    for r in records:
        key=(r["a"],r["b"],r["seed"])
        if r["seat"] in pairs[key]:raise ValueError("Duplicate seat in paired arena")
        pairs[key][r["seat"]]=r
    out={}
    for k,p in pairs.items():
        if len(p)!=2:continue
        if p[0]["opening"]!=p[1]["opening"]:raise ValueError("Opening mismatch after swapping agents")
        out[k]=.5*(score(p[0])+score(p[1]))
    return out

def interval(v,seed=911723):
    x=np.asarray(v,np.float64)
    rng=np.random.default_rng(seed)
    samples=np.concatenate([rng.choice(x,(400,len(x))).mean(axis=1) for _ in range(25)])
    lo,hi=np.percentile(samples,[2.5,97.5])
    return dict(mean=float(x.mean()),lo95=float(lo),hi95=float(hi),pairs=len(x))

def sign(pairs):
    positive=sum(s>.5 for s in pairs)
    negative=sum(s<.5 for s in pairs)
    n=positive+negative
    return min(1.,2*sum(math.comb(n,i) for i in range(min(positive,negative)+1))/2**n) if n else 1.

def build():
    rankings,training,contrasts={},{},{}
    for folder in sorted((ROOT/"raw").glob("swb-research-*")):
        results=folder/"results"
        mode=json.loads((folder/"contract.json").read_bytes())["mode"]
        table={}
        for path in sorted(results.glob("*/arena.json")):
            dat=json.loads(path.read_bytes());rows=dat["records"];pairs=paired(rows)
            if not pairs:continue
            label=path.parent.name
            table[label]=pairs
            summary=interval(list(pairs.values()))
            cut=sum(r["truncated"] for r in rows)
            rankings[mode+"/"+label]=dict(**summary,complete=dat["complete"],draws=sum(r["winner"] not in (0,1) for r in rows),
                 games=len(rows),score_wins=sum(score(r)==1 for r in rows),paired_sign_p=sign(pairs.values()),
                 truncations=cut,score_if_censored_all_lost=summary["mean"]-.5*cut/len(rows),
                 score_if_censored_all_won=summary["mean"]+.5*cut/len(rows),
                 stats=dat["stats"])
        for label,d in table.items():
            if not label.endswith("-deployed"):continue
            for other in ("actors","search-both"):
                ref=table.get(label.removesuffix("deployed")+other,{})
                keys=sorted(d.keys()&ref.keys())
                if keys:
                    contrasts[mode+"/"+label+" minus "+other]=interval([d[k]-ref[k] for k in keys])
        for path in sorted(results.glob("*/learning.jsonl")):
            lines=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            if not lines:continue
            sums={k:sum(r.get(k,0) for r in lines) for k in ("commands","turns","games","rows","groups","optimizer_steps","skips","truncations","mulligan_external",
                      "selected_multistep","committed_continuations","discarded_continuations","simulated_steps","guided_simulated_steps","exact_simulated_steps",
                      "exact_complete","exact_attempts","unpruned_search","searches","fusion_retry_filtered_roots","rollout_seconds","optimizer_seconds")}
            outcomes=path.parent/"games.jsonl"
            if outcomes.exists():
                recorded=[json.loads(s) for s in outcomes.read_text().splitlines() if s.strip()]
                sums["commands_in_censored_games"]=sum(r["commands"] for r in recorded if r["truncated"])
                sums["commands_in_finished_games"]=sum(r["commands"] for r in recorded if not r["truncated"])
                sums["recorded_finished_games"]=sum(not r["truncated"] for r in recorded)
            training[mode+"/"+path.parent.name]=dict(updates=len(lines),latest_change=lines[-1]["changed_actor"],**sums)
    return dict(arenas=rankings,training=training,within_opening_differences=contrasts)
if __name__=="__main__":
    data=build()
    p=ROOT/"RESULTS.json";tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2)+"\n");tmp.replace(p)
    for name,r in data["arenas"].items():print(name,r["games"],round(r["mean"],3),[round(r[k],3) for k in ("lo95","hi95")])

