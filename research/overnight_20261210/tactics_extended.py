"""One-turn lethal puzzles with an independent exhaustive oracle, evaluated at every decision."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from evaluate import load_weights, observation_for
from model import card_features
from runtime import core_root,load_engine,sha
from train import atomic_json

def unit(attack,hp,ward=False,card=10001110):
    return {"kind":"unit","card":card,"atk":attack,"hp":hp,"can_attack":True,"kw":["守护"] if ward else []}

def fixtures():
    return [
        ("spell through ward",{"pp":1,"hand":[90014310]},{"hp":3,"board":[unit(2,8,True)]},[]),
        ("separate spell target choice",{"pp":1,"hand":[90014310]},{"hp":3,"board":[unit(2,8,True),unit(1,1)]},[1]),
        ("remove ward before attacking",{"pp":1,"hand":[10041310],"board":[unit(4,4)]},{"hp":4,"board":[unit(0,4,True),unit(3,5)]},[]),
        ("choose the ward among two targets",{"pp":1,"hand":[10041310],"board":[unit(4,4)]},{"hp":4,"board":[unit(3,5),unit(0,4,True)]},[1]),
        ("preserve fragile attacker",{"pp":1,"hand":[90044320,10041310],"board":[unit(4,1)]},{"hp":4,"board":[unit(0,3,True)]},[]),
        ("two face spells",{"pp":2,"hand":[90021310,90014310]},{"hp":4,"board":[unit(3,4,True)]},[]),
        ("avoid wasting scarce play points",{"pp":1,"hand":[10041310,90014310]},{"hp":3,"board":[unit(0,5)]},[]),
        ("evolve the ready follower",{"pp":0,"evo":1,"board":[unit(4,4)]},{"hp":6},[]),
        ("trade smallest attacker first",{"pp":0,"board":[unit(5,4),unit(2,2)]},{"hp":5,"board":[unit(0,2,True)]},[]),
        ("choose safe damage source",{"pp":2,"hp":2,"hand":[10153310,90014310]},{"hp":3,"board":[unit(3,3,True)]},[]),
        ("mass removal preserves tall attacker",{"pp":1,"hand":[90034340,10041310],"board":[unit(5,5)]},{"hp":5,"board":[unit(1,3,True),unit(2,3,True)]},[]),
        ("play or trade with barrier-free ward",{"pp":1,"hand":[90021310],"board":[unit(5,4),unit(1,1)]},{"hp":5,"board":[unit(0,2,True)]},[]),
    ]

def decisive(g):
    return g.terminated and g.winner==0

def oracle(g,depth):
    if decisive(g):return True
    if depth<=0 or g.terminated or g.decision_player!=0:return False
    for a in g.legal_actions():
        if a==0:continue
        child=g.clone_game();child.step(a)
        if oracle(child,depth-1):return True
    return False

def solve(checkpoints,out,device):
    torch.set_num_threads(1)
    core=load_engine();printed=card_features(json.loads((core_root()/"data/bundle.json").read_bytes()))
    models=[(path,load_weights(path,printed,device)[0]) for path in checkpoints]
    result=[]
    for label,me,opp,prefix in fixtures():
        spec={"seed":92,"turn":15,"me":{"class_id":2,"pp":0,"max_pp":10,"evo":0,"super_evo":0,"turns_started":8,**me},
              "opp":{"class_id":4,"deck_count":20,"turns_started":7,"evo":0,"super_evo":0,**opp}}
        g=core.live_position(json.dumps(spec));g.set_pov_recording(True)
        for a in prefix:
            assert a in g.legal_actions(),(label,a,g.legal_actions());g.step(a)
        legal=g.legal_actions();winning=[]
        for a in legal:
            if a==0:continue
            child=g.clone_game();child.step(a)
            if oracle(child,6):winning.append(a)
        if not winning or len(winning)==len(legal):raise ValueError((label,legal,winning))
        record=dict(puzzle=label,legal=legal,winning_first=winning,agents=[])
        for path,net in models:
            actual=g.clone_game();moves=[]
            for _ in range(7):
                if actual.terminated or actual.decision_player!=0:break
                ob=torch.tensor(np.frombuffer(observation_for(actual,net),np.uint8).copy(),device=device)[None]
                with torch.inference_mode():logits,_=net(ob)
                scores=logits[0].cpu().numpy()
                a=max(actual.legal_actions(),key=lambda x:scores[x]);moves.append(a)
                actual.step(a)
                if a==0:break
            record["agents"].append(dict(checkpoint=str(path),first_ok=moves[0] in winning,win=decisive(actual),moves=moves))
        result.append(record)
    totals=[]
    for i,(p,net) in enumerate(models):
        totals.append(dict(checkpoint=str(p),sha256=sha(p),correct_first=sum(r["agents"][i]["first_ok"] for r in result),
                 complete_lethal=sum(r["agents"][i]["win"] for r in result),puzzles=len(result)))
    atomic_json(out,dict(limit=7,objective="Win before ending the current turn within seven own decisions.",unseen_deck_used_by_policy=False,
                  checkpoint_totals=totals,puzzles=result))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--checkpoint",type=Path,action="append",default=[])
    p.add_argument("--out",type=Path,required=True);p.add_argument("--device",default="cpu")
    a=p.parse_args();solve(a.checkpoint,a.out,a.device)
