"""Public, policy-guided turn proposals with an outcome-trained end-of-turn critic."""
from dataclasses import dataclass
import numpy as np
import torch
from end_value import features
from turn_search import Plan, ZERO, fallback, generate, public_worlds, legal, observe, signature

@dataclass
class Branch:
    root: int
    first: int
    worlds: tuple
    turn: int
    actions: tuple=()
    expected: tuple=()
    marks: tuple=()
    prev: tuple=()
    value: float=0.
    reason: str=""
    certain: bool=False

def policy_scores(parent, observations, batch=96):
    result=[]
    with torch.inference_mode():
        for start in range(0,len(observations),batch):
            x=torch.from_numpy(np.stack(observations[start:start+batch])).to(parent.device)
            with torch.autocast(parent.device.type,dtype=torch.float16,enabled=parent.device.type=="cuda"):
                logits,_=parent.net(x)
            result.extend(logits.float().cpu().numpy())
    return result

def propose(core,roots,parent,value,stats,cfg):
    # Roots carry the real game only for its audited public export. Hypothetical
    # children can be created exclusively by cloning independent public worlds.
    result=[None]*len(roots);branches=[];pivot={}
    scores=policy_scores(parent,[r[1] for r in roots])
    for i,(g,o,moves) in enumerate(roots):
        if len(moves)==1 or o[1]!=1 or not o[2]:
            result[i]=fallback(moves,"forced_or_pending");continue
        if o[5]<=12:
            candidates=generate(core,g,o,moves,stats,**cfg)
            wins=[p for p in candidates if p.reason=="terminal" and p.features[0]>.999]
            if wins:
                result[i]=wins
                stats["guided_certificate"]+=1
                continue
        spec=core.live_view(g,g.decision_player,0,include_redraw_counts=True)
        worlds=public_worlds(core,spec,cfg["worlds"])
        masks=[legal(w) for w in worlds]
        orig=o[1808:2704].reshape(112,8)[list(moves)]
        if any(m!=moves for m in masks) or any(not np.array_equal(observe(w,0)[1808:2704].reshape(112,8)[list(moves)],orig) for w in worlds):
            result[i]=fallback(moves,"projection_fallback");continue
        ordered=sorted(moves,key=lambda a:(-scores[i][a],a))
        pivot[i]=ordered[0]
        # All legal moves remain options. The most probable first moves receive
        # independent full-turn forecasts, plus End Turn for an explicit baseline.
        first=list(dict.fromkeys(ordered[:4]+([0] if 0 in moves else [])))
        for a in first:
            branches.append(Branch(i,a,tuple(w.clone_game() for w in worlds),worlds[0].turn))
        result[i]=fallback(moves,"unexpanded_legal")
    pending=branches.copy()
    for depth in range(cfg["depth"]):
        if not pending:break
        if depth:
            logits=policy_scores(parent,[b.prev[0] for b in pending])
        next_pending=[]
        for j,b in enumerate(pending):
            before=tuple(observe(w,0) for w in b.worlds) if depth==0 else b.prev
            a=b.first if depth==0 else max(legal(b.worlds[0]),key=lambda n:logits[j][n])
            if depth:b.expected+=(b.marks[0],)
            b.actions+=(a,)
            for w in b.worlds:w.step(a)
            stats["guided_simulated_steps"]+=len(b.worlds)
            now=tuple(observe(w,0) for w in b.worlds)
            stopped=[w.terminated or w.truncated or w.turn!=b.turn or w.decision_player!=0 for w in b.worlds]
            marks=tuple(None if stop else signature(o,legal(w),prev) for w,o,prev,stop in zip(b.worlds,now,before,stopped))
            reveal=any(o[13]<prev[13] for o,prev in zip(now,before))
            diverged=len({o.tobytes() for o in now})!=1 or len(set(marks))!=1
            if any(stopped) or reveal or diverged or depth+1==cfg["depth"]:
                vals=[]
                for w,prev,o in zip(b.worlds,before,now):
                    if w.terminated and w.winner in (0,1):vals.append(1. if w.winner==0 else -1.)
                    else:
                        # Before an actual end command the observer still faces
                        # their own board. No rival private observation is scored.
                        f=features(prev if a==0 else o)
                        vals.append(float(value.predict(f[None])[0]))
                b.value=float(np.mean(vals))
                b.certain=all(w.terminated and w.winner==0 for w in b.worlds)
                b.reason="guided_terminal" if b.certain else "guided_pass" if a==0 else "guided_reveal" if reveal or diverged else "guided_horizon"
            else:
                b.prev=now;b.marks=marks;next_pending.append(b)
        pending=next_pending
    by_root={}
    for b in branches:by_root.setdefault(b.root,[]).append(b)
    for i,items in by_root.items():
        base=next(b.value for b in items if b.first==pivot[i])
        by_action={}
        for b in items:
            f=ZERO.copy()
            f[0]=float(b.certain)
            f[1]=np.clip(b.value-base,-1.,1.)
            by_action[b.first]=Plan(b.actions,b.expected,f,b.reason)
        winners=[p for p in by_action.values() if p.features[0]>.999]
        result[i]=winners or [by_action.get(p.actions[0],p) for p in result[i]]
        stats["guided_roots"]+=1
        stats["guided_offered_multistep"]+=sum(len(p.actions)>1 for p in result[i])
    return result

