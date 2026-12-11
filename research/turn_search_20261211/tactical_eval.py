"""Actual complete-turn execution on a frozen 240-position, independently re-solved bank."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
import torch
from experiment import Player,make_row,save_json
from runtime import load_engine,sha
from tactical_stress import game
from tactics_extended import oracle
from turn_search import observe,legal,signature,generate,fallback

def load_cases(core, source):
    cases=json.loads(source.read_bytes())["rows"]
    for r in cases:
        g=game(core,r["spec"],r["prefix"])
        winning=[]
        for a in legal(g):
            if a==0:continue
            c=g.clone_game();c.step(a)
            if oracle(c,6):winning.append(a)
        if set(winning)!=set(r["winning"]) or tuple(r["legal"])!=legal(g):
            raise RuntimeError("Frozen puzzle changed under qualified rules: "+r["family"])
    return cases

def solve(model,core,cases,mode,batch_size=32,guide=None):
    from fusion_retry import Memory
    limited=mode.startswith("retry_")
    if limited:mode=mode.removeprefix("retry_")
    results=[]
    stats=Counter()
    for off in range(0,len(cases),batch_size):
        part=cases[off:off+batch_size]
        gs=[game(core,r["spec"],r["prefix"]) for r in part]
        memories=[Memory() for _ in gs] if limited else None
        def execute(i,g,a):
            if memories is None:g.step(a)
            else:memories[i].apply(core,g,a)
        paths=[[] for _ in gs]
        queues=[[] for _ in gs]
        prev=[None for _ in gs]
        for tick in range(7):
            waiting=[]
            guide_requests=[]
            for i,g in enumerate(gs):
                if g.terminated or g.truncated or g.decision_player!=0 or 0 in paths[i]:continue
                o=observe(g);mask=legal(g)
                blocked=memories[i].blocked(core,g) if limited else set()
                allowed=tuple(a for a in mask if a not in blocked) or mask
                if queues[i]:
                    mark,act=queues[i][0]
                    revisit=mode=="guided" and act==0 and len(mask)>1
                    if not revisit and act in allowed and mark==signature(o,mask,prev[i]):
                        queues[i].pop(0);prev[i]=o;execute(i,g,act);paths[i].append(act)
                        stats["committed"]+=1
                        continue
                    queues[i]=[]
                if mode=="guided":
                    guide_requests.append((i,g,o,mask))
                    continue
                if mode=="exact":
                    from exact_mode import propose as enumerate_turn
                    plans=enumerate_turn(core,g,o,mask,stats,guide[1],dict(width=3,depth=6,cap=40,keep=7,worlds=2))
                elif mode=="certificate":
                    plans=generate(core,g,o,mask,stats) if o[5]<=12 else []
                    plans=[p for p in plans if p.reason=="terminal" and p.features[0]>.999] or fallback(mask,"actor_incumbent")
                else:
                    plans=generate(core,g,o,mask,stats,finish_pruned=mode!="no_forced_end") if mode in ("turn","no_forced_end") else fallback(mask,"action")
                if allowed!=mask:plans=[p for p in plans if p.actions[0] in allowed] or fallback(allowed,"retry_control")
                waiting.append((i,plans,make_row(o,plans)))
            if guide_requests:
                from guided import propose
                cfg=dict(width=3,depth=6,cap=40,keep=7,worlds=2)
                pp=propose(core,[(g,o,m) for _,g,o,m in guide_requests],*guide,stats,cfg)
                for (i,g,o,m),plans in zip(guide_requests,pp):waiting.append((i,plans,make_row(o,plans)))
            if not waiting:continue
            with torch.inference_mode():
                dist,_=model.distributions([r for _,_,r in waiting])
                choices=dist.logits.argmax(1).cpu().tolist()
            for (i,plans,row),chosen in zip(waiting,choices):
                p=plans[chosen]
                queues[i]=list(zip(p.expected,p.actions[1:]))
                prev[i]=row.obs
                execute(i,gs[i],p.actions[0]);paths[i].append(p.actions[0])
        for j,(g,r,path) in enumerate(zip(gs,part,paths)):
            results.append(dict(case=off+j,family=r["family"],moves=path,first_correct=path[0] in r["winning"],
                                won_turn=g.terminated and g.winner==0))
    return results,dict(stats)

def run(args):
    torch.set_num_threads(2)
    core=load_engine()
    cases=load_cases(core,args.suite)
    model=Player(args.checkpoint,args.device,False)
    output={}
    modes=["action","turn"]
    directory=args.checkpoint.parent.name
    if directory.endswith("-no_forced_end"):modes.append("no_forced_end")
    if directory.endswith("-guided"):modes.append("guided")
    if directory.endswith("-exact"):modes.append("exact")
    if directory.endswith("-certificate"):modes.append("certificate")
    config=args.checkpoint.parent/"config.json"
    if config.exists():
        metadata=json.loads(config.read_bytes())
        if metadata.get("limit_fusion_retries"):modes.append("retry_"+metadata["mode"])
    guide=None
    if "guided" in modes or "exact" in modes:
        from end_value import PublicEndValue
        root=Path(__file__).resolve().parent
        guide=(Player(root/"raw/parent.pt",args.device,False) if "guided" in modes else None,PublicEndValue(root/"raw/end-critic-stream/value.npz"))
    for mode in modes:
        records,stats=solve(model,core,cases,mode,guide=guide)
        output[mode]=dict(correct_first=sum(r["first_correct"] for r in records),solved=sum(r["won_turn"] for r in records),
                          cases=len(records),records=records,stats=stats)
    save_json(args.out,dict(suite_sha256=sha(args.suite),model_sha256=sha(args.checkpoint),verified_labels=len(cases),modes=output))
    print({k:(v["solved"],v["cases"]) for k,v in output.items()})

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--suite",type=Path,default=Path(__file__).resolve().parents[1]/"overnight_20261210/raw/tactical-stress-suite.json")
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",default="cuda")
    run(p.parse_args())

