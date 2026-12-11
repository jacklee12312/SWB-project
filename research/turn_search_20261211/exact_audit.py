"""Measure finite exhaustive-search coverage on real, held-out, public within-turn roots."""
import argparse
from collections import Counter,deque
import json
from pathlib import Path
import time
import numpy as np
from experiment import opening, save_json
from runtime import core_root,load_engine
from scripted import board_move
from turn_search import INITIAL_WEIGHTS,generate,public_worlds,observe,legal,signature,value_features

def exact(core,g,actions,node_cap,depth_cap,depth_first=False):
    worlds=public_worlds(core,core.live_view(g,g.decision_player,0,include_redraw_counts=True),2)
    root=tuple(observe(w,0) for w in worlds)
    if any(legal(w)!=actions for w in worlds):return {"eligible":False}
    descriptors=observe(g)[1808:2704].reshape(112,8)[list(actions)]
    if any(not np.array_equal(o[1808:2704].reshape(112,8)[list(actions)],descriptors) for o in root):return {"eligible":False}
    base=np.mean([value_features(w,o) for w,o in zip(worlds,root)],axis=0)
    turn=worlds[0].turn
    queue=deque([(worlds,(),root)])
    n=0;leaves=0;depth_pruned=0;chance=0;best=-1e10;line=None;best_first=set()
    while queue and n<node_cap:
        gs,path,obs=queue.pop() if depth_first else queue.popleft()
        moves=legal(gs[0])
        for act in moves:
            if n==node_cap:
                # The current node may still have unvisited children even if
                # no other node remains queued.
                queue.appendleft((gs,path,obs));break
            cs=tuple(w.clone_game() for w in gs)
            for c in cs:c.step(act)
            n+=1
            nxt=tuple(observe(c,0) for c in cs)
            ended=[c.terminated or c.truncated or c.turn!=turn or c.decision_player!=0 for c in cs]
            reveal=any(int(o[13])<int(p[13]) for o,p in zip(nxt,obs))
            marks=[None if e else signature(o,legal(c)) for c,o,e in zip(cs,nxt,ended)]
            visible_branch=(len(set(marks))>1 or reveal)
            child=path+(act,)
            if all(ended) or visible_branch:
                leaves+=1
                chance+=int(visible_branch and not all(ended))
                features=np.mean([value_features(c,o) for c,o in zip(cs,nxt)],axis=0)-base
                score=float(INITIAL_WEIGHTS@features)
                if score>best+1e-5:
                    best,line,best_first=score,child,{child[0]}
                elif abs(score-best)<1e-5:
                    best_first.add(child[0])
            elif len(child)>=depth_cap:
                depth_pruned+=1
            else:
                queue.append((cs,child,nxt))
    flags=Counter()
    plans=generate(core,g,observe(g),actions,flags)
    finished=[p for p in plans if p.reason in ("terminal","passed","public_chance","reveal")]
    bounded=max((float(p.features@INITIAL_WEIGHTS) for p in finished),default=None)
    certified=not queue and depth_pruned==0
    if certified and bounded is not None and bounded>best+1e-4:
        raise AssertionError(("planner exceeded enumerated best",bounded,best))
    return dict(eligible=True,completed=certified,depth_pruned=depth_pruned,node_pruned=bool(queue),nodes=n,
                leaves=leaves,reveal_leaves=chance,best=best if line else None,best_line=line,best_first=sorted(best_first),
                bounded_best=bounded,bounded_complete_lines=len(finished),bounded_steps=flags["simulated_steps"],
                bounded_best_certified=bool(certified and bounded is not None and abs(bounded-best)<1e-4))

def run(out,per_deck,node_cap,depth_cap):
    core=load_engine();decks=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
    rows=[];start=time.monotonic()
    for i in range(per_deck*len(decks)**2):
        a,b=divmod(i%(len(decks)**2),len(decks));s=429100000+i
        g=opening(core,decks,a,b,s);rng=np.random.default_rng(s+41);prefix=[];used=set()
        while not g.terminated and not g.truncated and len(prefix)<400:
            t=g.turn;o=observe(g);acts=legal(g)
            phase="early" if 2<=t<6 else "middle" if 6<=t<11 else "late" if t>=11 else None
            if phase and phase not in used and len(acts)>1 and o[1]==1 and rng.random()<.48:
                used.add(phase)
                result=exact(core,g,acts,node_cap,depth_cap)
                rows.append(dict(seed=s,a=a,b=b,turn=t,phase=phase,actions=len(acts),prefix=prefix.copy(),**result))
            if len(used)==3:break
            action=board_move(o,acts,rng)
            prefix.append(action);g.step(action)
        save_json(out,dict(games=i+1,node_cap=node_cap,depth_cap=depth_cap,rows=rows,seconds=time.monotonic()-start,
                         complete=i+1==per_deck*len(decks)**2))
    print(Counter((r["phase"],r.get("completed")) for r in rows))

def extend(source,out,node_cap,depth_cap):
    bank=json.loads(source.read_bytes())
    if not bank["complete"]:raise ValueError("Need a complete smaller-budget bank")
    core=load_engine();decks=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
    unresolved=[r for r in bank["rows"] if r["eligible"] and not r["completed"]]
    old=json.loads(out.read_bytes()) if out.exists() else {}
    rows=old.get("rows",[]);start=time.monotonic()-old.get("seconds",0)
    done={(r["seed"],r["turn"]) for r in rows}
    for r in unresolved:
        if (r["seed"],r["turn"]) in done:continue
        g=opening(core,decks,r["a"],r["b"],r["seed"])
        for a in r["prefix"]:g.step(a)
        result=exact(core,g,legal(g),node_cap,depth_cap,depth_first=True)
        rows.append({k:r[k] for k in ("seed","turn","a","b","phase","prefix")} | result)
        save_json(out,dict(source=source.name,selected=len(unresolved),rows=rows,node_cap=node_cap,depth_cap=depth_cap,
                          seconds=time.monotonic()-start,complete=len(rows)==len(unresolved)))
    print("newly completed",sum(r.get("completed",False) for r in rows),"of",len(rows))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True,type=Path);p.add_argument("--per-deck",type=int,default=1)
    p.add_argument("--node-cap",type=int,default=800);p.add_argument("--depth-cap",type=int,default=10)
    p.add_argument("--extend",type=Path)
    args=p.parse_args()
    if args.extend:extend(args.extend,args.out,args.node_cap,args.depth_cap)
    else:run(args.out,args.per_deck,args.node_cap,args.depth_cap)

