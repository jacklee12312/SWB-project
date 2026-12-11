"""Diagnose a pending target selector using only a saved view and the player's known prefix."""
from collections import Counter, deque
from copy import deepcopy
import json
from pathlib import Path

from experiment import save_json
from tactical_stress import game
from tactics_extended import oracle
from turn_search import legal, observe, public_worlds, signature
from runtime import load_engine

ROOT=Path(__file__).resolve().parent

def seen(g):
    o=observe(g,0)
    return signature(o,legal(g))

def search(core, visible, prefix, real_mark, cap=192, depth=10):
    worlds=public_worlds(core,visible,2)
    for a in prefix:
        for g in worlds:
            if g.decision_player!=0 or a not in legal(g):return None,"prefix_illegal",0
            before=observe(g,0)
            g.step(a)
            if g.terminated or g.decision_player!=0 or observe(g,0)[13]<before[13]:return None,"prefix_reveal",0
    if any(seen(g)!=real_mark for g in worlds):return None,"projected_menu_mismatch",0
    start=worlds[0].turn
    queue=deque([(worlds,[])])
    count=0
    while queue:
        gs,path=queue.popleft()
        if len(path)>=depth:continue
        moves=legal(gs[0]);mark=seen(gs[0])
        if any(legal(g)!=moves or seen(g)!=mark for g in gs[1:]):continue
        for a in moves:
            if a==0:continue
            if count>=cap:return None,"node_limit",count
            children=tuple(g.clone_game() for g in gs)
            for c in children:c.step(a)
            count+=1
            line=path+[(mark,a)]
            if all(c.terminated and c.winner==0 for c in children):return line,"found",count
            if any(c.terminated or c.truncated or c.turn!=start or c.decision_player!=0 for c in children):continue
            if any(observe(c,0)[13]<observe(g,0)[13] for c,g in zip(children,gs)):continue
            queue.append((children,line))
    return None,"no_line",count

def run():
    core=load_engine()
    src=ROOT.parent/"overnight_20261210/raw/tactical-stress-suite.json"
    cases=[(i,r) for i,r in enumerate(json.loads(src.read_bytes())["rows"]) if r["family"]=="choose the ward among two targets"]
    rows=[]
    for i,r in cases:
        for variant in ("original","reversed_slots","negative_high_hp"):
            spec=deepcopy(r["spec"])
            if variant=="reversed_slots":spec["opp"]["board"].reverse()
            if variant=="negative_high_hp":spec["opp"]["hp"]=20
            g=game(core,spec,[])
            visible=core.live_view(g,0,0,include_redraw_counts=True)
            for a in r["prefix"]:g.step(a)
            turn=g.turn
            line,reason,expanded=search(core,visible,r["prefix"],seen(g))
            # The independent oracle is used only for grading.
            solvable=oracle(g.clone_game(),6)
            for mark,a in line or []:
                if seen(g)!=mark or a not in legal(g):break
                g.step(a)
            rows.append(dict(case=i,variant=variant,oracle=solvable,reason=reason,expanded=expanded,
                             actions=[a for _,a in line] if line else [],real_win=g.terminated and g.winner==0 and g.turn==turn))
    summary={}
    for variant in ("original","reversed_slots","negative_high_hp"):
        sel=[r for r in rows if r["variant"]==variant]
        summary[variant]=dict(cases=len(sel),oracle_wins=sum(r["oracle"] for r in sel),
                              proposed=sum(bool(r["actions"]) for r in sel),real_wins=sum(r["real_win"] for r in sel),
                              reasons=dict(Counter(r["reason"] for r in sel)))
    save_json(ROOT/"raw/pending-target-diagnosis.json",dict(summary=summary,rows=rows))
    print(summary)

if __name__=="__main__":run()

