"""Freeze and score a family-balanced, oracle-checked stress set. It is never used as training experience."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import numpy as np
import torch
from evaluate import load_weights, observation_for
from model import card_features
from runtime import core_root,load_engine,sha
from tactics_extended import fixtures,oracle,decisive
from train import atomic_json

def game(core,spec,prefix):
    g=core.live_position(json.dumps(spec));g.set_pov_recording(True)
    for action in prefix:g.step(action)
    return g

def make_suite(out):
    core=load_engine();rng=random.Random(120914);rows=[];attempts=0
    for family,me,opp,prefix in fixtures():
        seen=set();n=0
        for _ in range(260):
            if n>=20:break
            attempts+=1
            mine=deepcopy(me);enemy=deepcopy(opp)
            for side in (mine,enemy):
                for zone in ("hand","board"):rng.shuffle(side.get(zone,[]))
                for unit in side.get("board",[]):
                    if rng.random()<.5:unit["hp"]=max(1,unit["hp"]+rng.choice([-1,1]))
                    if rng.random()<.35:unit["atk"]=max(0,unit["atk"]+rng.choice([-1,1]))
            if "hp" not in mine:mine["hp"]=rng.choice([6,9,12,15,18,20])
            if rng.random()<.45:enemy["hp"]=max(1,enemy["hp"]+rng.choice([-1,1]))
            spec={"seed":92,"turn":15,"me":{"class_id":2,"pp":0,"max_pp":10,"evo":0,"super_evo":0,"turns_started":8,**mine},
                  "opp":{"class_id":4,"deck_count":20,"turns_started":7,"evo":0,"super_evo":0,**enemy}}
            key=json.dumps(spec,sort_keys=True)
            if key in seen:continue
            seen.add(key);g=game(core,spec,prefix);legal=g.legal_actions();winners=[]
            for a in legal:
                if a==0:continue
                y=g.clone_game();y.step(a)
                if oracle(y,6):winners.append(a)
            if not winners or len(winners)==len(legal):continue
            rows.append(dict(family=family,spec=spec,prefix=prefix,winning=winners,legal=legal));n+=1
    atomic_json(out,dict(seed=120914,attempts=attempts,rows=rows,domain="Synthetic one-turn lethal positions; equal number per template where possible."))
def evaluate(suite,checkpoint,out):
    core=load_engine();torch.set_num_threads(2)
    printed=card_features(json.loads((core_root()/"data/bundle.json").read_bytes()))
    net,update=load_weights(checkpoint,printed,"cpu")
    rows=json.loads(suite.read_bytes())["rows"]
    games=[game(core,r["spec"],r["prefix"]) for r in rows]
    first=np.zeros(len(rows),bool);pwin=np.zeros(len(rows));line=[[] for _ in rows];active=np.ones(len(rows),bool)
    for t in range(7):
        ids=np.flatnonzero(active)
        for at in range(0,len(ids),40):
            group=ids[at:at+40]
            x=np.stack([np.frombuffer(observation_for(games[i],net),np.uint8) for i in group])
            with torch.inference_mode(): logits,_=net(torch.from_numpy(x))
            for scores,i in zip(logits.numpy(),group):
                g=games[i];legal=g.legal_actions()
                if t==0 and legal!=rows[i]["legal"]:raise ValueError("Frozen legal set changed")
                legal_scores=scores[legal]
                probs=np.exp(legal_scores-legal_scores.max());probs/=probs.sum()
                a=legal[int(legal_scores.argmax())]
                if t==0:
                    first[i]=a in rows[i]["winning"]
                    pwin[i]=sum(p for j,p in zip(legal,probs) if j in rows[i]["winning"])
                line[i].append(a);g.step(a)
                if a==0 or g.terminated or g.decision_player!=0:active[i]=False
    details=[dict(family=r["family"],first=bool(first[i]),mass=float(pwin[i]),complete=decisive(games[i]),actions=line[i]) for i,r in enumerate(rows)]
    by_family={}
    for family in dict.fromkeys(r["family"] for r in rows):
        subset=[r for r in details if r["family"]==family]
        by_family[family]={k:sum(r[k] for r in subset)/len(subset) for k in ["first","mass","complete"]}|{"n":len(subset)}
    summary={k:float(np.mean([r[k] for r in by_family.values()])) for k in ["first","mass","complete"]}
    atomic_json(out,dict(suite_sha256=sha(suite),checkpoint_sha256=sha(checkpoint),update=update,checkpoint=str(checkpoint),
               summary_equal_family=summary,puzzles=len(rows),by_family=by_family,cases=details))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--suite",type=Path,required=True);p.add_argument("--checkpoint",type=Path);p.add_argument("--out",type=Path)
    a=p.parse_args()
    if a.checkpoint:evaluate(a.suite,a.checkpoint,a.out)
    else:make_suite(a.suite)
