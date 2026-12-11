"""Replay every first-update action-PPO time limit from the common parent; verify action digests."""
from collections import Counter, deque
from datetime import datetime
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch

from experiment import Player,make_row,opening,save_json
from runtime import core_root,load_engine
from turn_search import fallback,legal,observe,signature

ROOT=Path(__file__).resolve().parent
RAW=ROOT/"raw"
END=datetime.fromisoformat("2026-12-11T08:17:00+08:00").timestamp()
def run():
    torch.set_num_threads(1)
    targets={}
    for file in RAW.glob("swb-research-*/results/s*-action/games.jsonl"):
        model_seed=int(file.parent.name.split("-")[0][1:])
        for line in file.read_text().splitlines():
            r=json.loads(line)
            if r["update"]!=1 or not r["truncated"]:continue
            k=(model_seed,r["seed"])
            if k in targets and r["trace"]!=targets[k]["trace"]:raise ValueError("Inconsistent initial sampling across repeated trials")
            targets[k]=r
    targets=sorted(targets.items())
    core=load_engine();model=Player(RAW/"parent.pt","cpu",False)
    decks=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
    gs=[opening(core,decks,r["a"],r["b"],r["seed"]) for _,r in targets]
    rngs=[np.random.default_rng(np.random.SeedSequence([seed+717,r["seed"],r["seat"]])) for (seed,_),r in targets]
    actions=[bytearray() for _ in gs];tails=[deque(maxlen=128) for g in gs];turns=[Counter() for _ in gs]
    menus=[Counter() for _ in gs];previous=[None]*len(gs)
    steps=0
    while True:
        if time.time()>=END or (RAW/"stop-study").exists():raise TimeoutError("Local closeout")
        items=[(i,g,observe(g),legal(g)) for i,g in enumerate(gs) if not(g.terminated or g.truncated) and len(actions[i])<2000]
        if not items:break
        rows=[];ids=[]
        for i,g,o,m in items:
            if len(m)>1:
                rows.append(make_row(o,fallback(m,"action")));ids.append(i)
        pp={}
        if rows:
            with torch.inference_mode():probs=model.distributions(rows)[0].probs.numpy()
            for i,row,pr in zip(ids,rows,probs):pp[i]=pr[:len(row.first)].astype(np.float64)
        for i,g,o,m in items:
            prob=pp.get(i,np.ones(1));idx=int(rngs[i].choice(len(m),p=prob/prob.sum()));a=m[idx]
            action_semantics=o[1808:2704].reshape(112,8)[a]
            d=json.loads(core.describe_action(g,a))
            semantic=(d.get("option") or {}).get("option_id") or d["type"]
            if previous[i]=="begin_fusion" and semantic=="fusion:cancel":menus[i]["immediate_cancel_pairs"]+=1
            previous[i]=semantic
            tails[i].append(dict(turn=g.turn,seat=g.decision_player,action=a,legal=list(m),kind=int(action_semantics[0]),
                                 semantic=semantic,descriptor=action_semantics.tolist(),visible_signature=signature(o,m).hex(),pp=int(o[6]),
                                 own_hp=int(o[4]),other_hp=int(o[5]),phase=int(o[1]),pending=o[976:984].tolist()))
            turns[i][g.turn]+=1;actions[i].append(a);g.step(a)
        steps+=1
        if steps%250==0:print("step",steps,"ongoing",len(items),flush=True)
    rows=[]
    for (((seed,_),r),g,acts,tail,count,menu) in zip(targets,gs,actions,tails,turns,menus):
        digest=hashlib.sha256(acts).hexdigest()
        rows.append(dict(seed=r["seed"],model_seed=seed,a=r["a"],b=r["b"],expected_commands=r["commands"],actual_commands=len(acts),
                         actions=acts.hex(),immediate_cancel_pairs=menu["immediate_cancel_pairs"],
                         digest_matches=digest==r["trace"],recorded_digest=r["trace"],local_digest=digest,
                         truncated=not g.terminated,turns=dict(count),tail=list(tail),
                         tail_commands=dict(Counter(x["action"] for x in tail)),
                         tail_masks=dict(Counter(",".join(map(str,x["legal"])) for x in tail)),
                         tail_visible_states=len({x["visible_signature"] for x in tail})))
    save_json(RAW/"capped-replay-diagnosis.json",dict(targets=len(rows),exact=sum(r["digest_matches"] for r in rows),
        reproduced_caps=sum(r["truncated"] for r in rows),cases=rows))
    print("targets",len(rows),"matched complete traces",sum(r["digest_matches"] for r in rows),"caps",sum(r["truncated"] for r in rows))

if __name__=="__main__":run()

