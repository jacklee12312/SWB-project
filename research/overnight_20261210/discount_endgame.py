"""Measure how the clock used for discounting changes the objectives of real, fully solved endgames."""
from collections import Counter
from pathlib import Path
import argparse
import json

import numpy as np

from belief_endgame import position,continuation,BANISH,SWEEP
from runtime import core_root,load_engine,sha
from train import atomic_json

CLOCKS=("win","command","handoff","turn")


def solve(game,clock,policy,depth=0):
    if depth>40:raise RuntimeError("terminal search depth")
    if game.terminated:return (1. if game.winner==0 else -1.),[]
    actions=game.legal_actions();who=game.decision_player
    if who==0 and policy=="visible":actions=[continuation(actions)]
    return (max if who==0 else min)((branch(game,a,clock,policy,depth) for a in actions),key=lambda v:v[0])


def branch(game,action,clock,policy,depth):
    who=game.decision_player
    turn=json.loads(game.player_information(who))["turn"] if clock=="turn" else 0
    child=game.clone_game();child.step(action)
    v,path=solve(child,clock,policy,depth+1)
    if not child.terminated:
        if clock=="turn":
            changes=int(json.loads(child.player_information(who))["turn"])-int(turn)
            assert changes in (0,1)
        else:
            changes={"win":0,"command":1,"handoff":int(child.decision_player!=who)}[clock]
        v*=.99**changes
    return v,[int(action),*path]


def interval(v,base):
    # Whether fixed common strategy on action a beats even the per-world upper bound of *every* alternative.
    # All utility differences are affine in p=P(targeted banish); intersect those strict half-spaces.
    left=0.;right=1.
    for other in base:
        da,db=v[0]-other[0],v[1]-other[1]
        if abs(da-db)<1e-12:
            if db<=0:return []
            continue
        crossing=-db/(da-db)
        if da>db:left=max(left,crossing)
        else:right=min(right,crossing)
    return [left,right] if left+1e-12<right else []


def run(out):
    core=load_engine();rows={};cert={};g0,_=position(core,BANISH,114739);g1,_=position(core,SWEEP,114739)
    assert (g0.player_information(0),g0.observation_v6(0),g0.mask())==(g1.player_information(0),g1.observation_v6(0),g1.mask())
    for clock in CLOCKS:
        rows[clock]={}
        for a in g0.legal_actions():
            both={}
            for model in ("upper","visible"):
                values=[];lines=[]
                for g in (g0,g1):
                    v,line=branch(g,a,clock,model,0)
                    c=g.clone_game()
                    for step in line:
                        assert c.mask()[step];c.step(step)
                    assert c.terminated and (v>0)==(c.winner==0)
                    values.append(v);lines.append(line)
                both[model]=dict(values=values,lines=lines)
            rows[clock][str(a)]=both
        cert[clock]={a:interval(b["visible"]["values"],[z["upper"]["values"] for other,z in rows[clock].items() if a!=other]) for a,b in rows[clock].items()}
    assert rows["win"]["1"]["visible"]["values"]==[1.,-1.] and rows["win"]["2"]["visible"]["values"]==[-1.,1.]
    assert cert["win"]["1"]==[.5,1.] and cert["win"]["2"]==[0.,.5]
    atomic_json(out,dict(clocks=CLOCKS,discount=.99,rows=rows,certified_open_prior_intervals=cert,binding=sha(core_root()/"python/swb_core.pyd"),
        scope="Root utilities are +1 win and -1 loss. Multiply by gamma once for every nonterminal command (or actual handoff/new turn). Upper solves perfect-information minimax per world; visible follows one legal-list-only policy for both worlds after the first move, so its lower bound is attainable. Intervals certify the first move strictly dominates every competitor upper bound at interior priors. Loss timing is also adversarial. These imported terminal cases use two possible private replies. Probabilities p are hypothetical."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);run(p.parse_args().out)
