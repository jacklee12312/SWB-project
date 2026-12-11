"""Enumerate complete common-information turn segments; fall back explicitly on any coverage limit."""
from dataclasses import dataclass
import numpy as np
from end_value import features
from turn_search import Plan,ZERO,generate,fallback,legal,observe,public_worlds,signature

@dataclass
class Leaf:
    path: tuple
    expected: tuple
    reason: str
    terminal: np.ndarray
    inputs: list

def solve(core,game,o,moves,value,stats,cap=192,depth=10,world_count=2):
    if len(moves)==1 or o[1]!=1 or not o[2]:
        return fallback(moves,"exact_forced_or_pending")
    spec=core.live_view(game,game.decision_player,0,include_redraw_counts=True)
    roots=public_worlds(core,spec,world_count)
    observed=tuple(observe(g,0) for g in roots)
    descriptors=o[1808:2704].reshape(112,8)[list(moves)]
    if any(legal(g)!=moves for g in roots) or any(not np.array_equal(x[1808:2704].reshape(112,8)[list(moves)],descriptors) for x in observed):
        stats["exact_projection_fallback"]+=1
        return fallback(moves,"exact_projection_fallback")
    stats["exact_attempts"]+=1
    root_turn=roots[0].turn
    stack=[(roots,observed,(),(),None)]
    visited=0;leaves=[]
    def incomplete(reason):
        stats["exact_"+reason]+=1
        stats["exact_simulated_steps"]+=visited*world_count
        return None
    while stack:
        gs,prev,path,marks,arrived=stack.pop()
        for a in legal(gs[0]):
            if visited>=cap:return incomplete("node_limit")
            next_games=tuple(g.clone_game() for g in gs)
            for g in next_games:g.step(a)
            visited+=1
            obs=tuple(observe(g,0) for g in next_games)
            line=path+(a,)
            expected=marks+((arrived,) if path else ())
            terminal=np.array([float(1 if g.winner==0 else -1) if g.terminated and g.winner in (0,1) else np.nan for g in next_games],np.float32)
            ended=[g.terminated or g.truncated or g.turn!=root_turn or g.decision_player!=0 for g in next_games]
            reveal=any(q[13]<p[13] for p,q in zip(prev,obs))
            # Whole public observations agree before a shared suffix may be chosen.
            diverged=len(set(x.tobytes() for x in obs))>1 or len(set(ended))>1
            if any(ended) or reveal or diverged:
                reason="exact_terminal" if np.isfinite(terminal).all() else "exact_pass" if a==0 else "exact_reveal"
                leaf_inputs=[features(p if a==0 else q) for p,q in zip(prev,obs)]
                leaves.append(Leaf(line,expected,reason,terminal,leaf_inputs))
                continue
            if len(line)>=depth:return incomplete("depth_limit")
            next_mask=legal(next_games[0])
            if any(legal(g)!=next_mask for g in next_games[1:]):return incomplete("mask_difference")
            guard=signature(obs[0],next_mask,prev[0])
            stack.append((next_games,obs,line,expected,guard))
    stats["exact_simulated_steps"]+=visited*world_count
    stats["exact_complete"]+=1
    stats["exact_leaves"]+=len(leaves)
    values=value.predict(np.stack([x for leaf in leaves for x in leaf.inputs])).reshape(len(leaves),world_count)
    best={}
    for leaf,estimate in zip(leaves,values):
        outcomes=np.where(np.isfinite(leaf.terminal),leaf.terminal,estimate)
        q=float(outcomes.mean())
        win=bool(np.all(leaf.terminal==1))
        loss=bool(np.all(leaf.terminal==-1))
        f=ZERO.copy();f[0]=float(win)-float(loss);f[1]=q
        key=(int(win)-int(loss),q,-len(leaf.path))
        if leaf.path[0] not in best or key>best[leaf.path[0]][0]:
            best[leaf.path[0]]=(key,Plan(leaf.path,leaf.expected,f,leaf.reason))
    if set(best)!=set(moves):raise AssertionError("Exact search did not cover every legal root")
    plans=[best[a][1] for a in moves]
    winning=[p for p in plans if p.features[0]>.999]
    return winning or plans

def propose(core,g,o,moves,stats,value,cfg,node_cap=192):
    candidates=solve(core,g,o,moves,value,stats,cap=node_cap,world_count=cfg["worlds"])
    if candidates is not None:return candidates
    # The enumeration failed to finish. Partial DFS results would favor the
    # earliest expanded roots, so this position uses the separately tested beam.
    return generate(core,g,o,moves,stats,**cfg,finish_pruned=False)

