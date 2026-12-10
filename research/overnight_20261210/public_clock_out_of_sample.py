"""Evaluate the finite information-set planner's chosen behavioral policy on fresh chance tapes."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from public_clock_decision import build
from runtime import load_engine, sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


def observation(w,encoding):
    return getattr(w,"observation_"+encoding)(),w.mask()


def fit(worlds,encoding,left,metric):
    legal=list(worlds[0].legal_actions())
    assert all(w.legal_actions()==legal for w in worlds)
    best=-1;plan=None
    for a in sorted(legal):
        groups=defaultdict(list);won=0;children={}
        for w in worlds:
            child=w.clone_game();_,end,cut=child.step(a);metric["native_transitions"]+=1
            if end or cut:won+=child.winner==0
            elif a!=0 and child.decision_player==0 and left>1:
                groups[observation(child,encoding)].append(child)
        for key,group in groups.items():
            value,policy=fit(group,encoding,left-1,metric);won+=value;children[key]=policy
        if won>best:best=won;plan=(a,children)
        if best==len(worlds):break
    return best,plan


def execute(world,encoding,plan,left):
    fallback=0;trace=[]
    for _ in range(left):
        a,children=plan if plan is not None else (0 if world.mask()[0] else world.legal_actions()[0],{})
        fallback+=plan is None
        assert world.mask()[a];_,end,cut=world.step(a);trace.append(a)
        if end or cut or a==0 or world.decision_player!=0:break
        plan=children.get(observation(world,encoding))
    return world.winner==0,fallback,trace


def roots_for(core,order):
    for seed in range(738500,738570):
        found=build(core,seed,order,spend=True)
        if found:return found[0]
    raise ValueError("Missing qualified physical setup")


def fit_root_group(roots,seeds,encoding):
    groups=defaultdict(list);plans={};scores={};metric=Counter()
    for w in roots:
        for seed in seeds:
            c=w.diagnostic_future_chance_clone(seed)
            groups[observation(c,encoding)].append(c)
    wins=0
    for key,worlds in groups.items():
        score,plan=fit(worlds,encoding,4,metric);wins+=score
        plans[key]=plan;scores[hashlib.sha256(key[0]).hexdigest()]=dict(wins=score,worlds=len(worlds),first=plan[0])
    return plans,dict(fit_worlds=sum(map(len,groups.values())),fit_wins=wins,fit_by_root=scores,**metric)


def run():
    core=load_engine();records=[]
    train=range(982031,982095);test=range(7621431,7622455)
    raw=json.loads((RAW/"public-clock-all-actions.json").read_bytes())
    assert raw["binding"]==sha(core.__file__) and set(train).isdisjoint(test)
    for order in (True,False):
        roots=roots_for(core,order);per_method={}
        for encoding in ("v7","v8"):
            plans,info=fit_root_group(roots,train,encoding)
            reference=next(x["results"][encoding] for x in raw["cases"] if x["ward_first"]==order)
            assert info["fit_wins"]==reference["winning_weight"]
            cells=[];results={}
            for stage,w in zip(("third","second"),roots):
                plan=plans[observation(w,encoding)];fallback=0;wins=[];traces=Counter()
                for seed in test:
                    success,miss,path=execute(w.diagnostic_future_chance_clone(seed),encoding,plan,4)
                    fallback+=miss;wins.append(int(success));traces[tuple(path)]+=1
                cells.append(dict(stage=stage,wins=sum(wins),trials=len(wins),fallback_moves=fallback,
                                  paths=[dict(actions=list(k),visits=v) for k,v in sorted(traces.items())]))
                results[stage]=wins
            per_method[encoding]=dict(**info,heldout=cells,results=results)
        records.append(dict(ward_first=order,policies=per_method))
    import numpy as np
    pairs=[]
    for seed_index in range(len(test)):
        pairs.append(sum(r["policies"]["v8"]["results"][stage][seed_index]-
                         r["policies"]["v7"]["results"][stage][seed_index] for r in records for stage in ("third","second"))/4)
    x=np.asarray(pairs);rng=np.random.default_rng(822713)
    boot=np.array([rng.choice(x,size=len(x)).mean() for _ in range(5000)])
    scores={enc:sum(sum(c["wins"] for c in r["policies"][enc]["heldout"]) for r in records)/(4*len(test)) for enc in ("v7","v8")}
    atomic_json(RAW/"public-clock-out-of-sample.json",dict(binding=sha(core.__file__),fit_tapes=list(train),test_range=[test.start,test.stop],
        trials_per_policy=4*len(test),scores=scores,heldout_gain=float(x.mean()),paired_chance_95=np.quantile(boot,[.025,.975]).tolist(),data=records,
        scope="Fit a four-command exact planner separately per encoding and visible ward order on 64 fixed future chance tapes. Retain own actions and successive observations alongside the legal mask from the shared root onwards; no earlier history or true state enters the compiled action rule. Freeze every branch before 1,024 new tapes. An unseen observation uses END or the first legal command and is counted. Shares tapes across stage, board ordering and both policies in the paired interval. Comparison is conditional on these two imported board geometries and the four-command before-handoff objective."))


if __name__=="__main__":run()
