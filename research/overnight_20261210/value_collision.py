"""Solve a matched pair whose bounded observation aliases different turn-lethal values."""
import argparse
import hashlib
import json
from pathlib import Path
from runtime import load_engine
from train import atomic_json

def turn_solutions(g,budget):
    if g.terminated:return [] if g.winner!=0 else [[]]
    if g.decision_player!=0 or budget<=0:return []
    solutions=[]
    for a in g.legal_actions():
        if a==0:continue
        h=g.clone_game();h.step(a)
        for continuation in turn_solutions(h,budget-1):
            solutions.append([a]+continuation)
    return solutions

def run(out):
    core=load_engine();results=[]
    for cid in (10021110,90021120):
        # The dead body was a one-cost Storm or ordinary one-cost follower.
        x={"seed":127,"turn":9,"me":{"class_id":5,"pp":10,"max_pp":10,"turns_started":5,"evo":0,"super_evo":0,
           "hand":[10051310]+[10002120]*8,"deck":[10002120]*40,"board":[{"card":cid,"atk":1,"hp":1,"can_attack":True}]},
           "opp":{"class_id":2,"hp":1,"deck":[10002120]*40,"evo":0,"super_evo":0,"board":[{"card":10002120,"atk":2,"hp":20}]}}
        g=core.scenario(json.dumps(x));g.set_pov_recording(True);g.step(11)
        for _ in range(64):g.step(0)
        assert not g.terminated and g.decision_player==0
        solutions=turn_solutions(g,7)
        # Independently identify whether any non-terminal path is still expandable after the search horizon.
        def has_deeper(h,k):
            if h.terminated or h.decision_player!=0:return False
            for a in h.legal_actions():
                if a==0:continue
                if k==0:return True
                child=h.clone_game();child.step(a)
                if has_deeper(child,k-1):return True
            return False
        results.append(dict(dead=cid,observation_v4=hashlib.sha256(g.observation_v4()).hexdigest(),
                       observation_v5=hashlib.sha256(g.observation_v5()).hexdigest(),legal=g.legal_actions(),
                       winning_first=sorted({line[0] for line in solutions}),witness=min(solutions,key=len) if solutions else [],
                       winning_lines=len(solutions),unexpanded=has_deeper(g,7)))
    a,b=results
    assert a["legal"]==b["legal"] and a["observation_v4"]==b["observation_v4"] and a["observation_v5"]!=b["observation_v5"]
    assert a["winning_lines"] and not b["winning_lines"] and not a["unexpanded"] and not b["unexpanded"],results
    atomic_json(out,dict(horizon=7,outcome="Win before passing this turn; all non-pass continuations exhausted.",worlds=results))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();run(a.out)
