"""Confirm the Runecraft checkpoint comparison against the same frozen player and decks."""
import json
from pathlib import Path
import time

import numpy as np
import torch

from evaluate import load_weights
from model import card_features
from runtime import Matches, core_root, sha
from train import atomic_json, clock

LAB=Path(__file__).resolve().parent
RAW=LAB/"raw"
CUT=1796862000  # 08:20 Beijing, before the resource closeout
ROLLOUT_SEEDS=12


def key(row):
    return row["roll"],row["opponent_deck"],row["pilot_seat"]


def stats(cases,n):
    paired={}
    for row in cases:
        paired.setdefault(key(row),{})[row["pilot"]]=row
    d=np.zeros((7,n,2));base=np.zeros_like(d)
    for (roll,opp,seat),p in paired.items():
        assert p["1m"]["initial_digest"]==p["10m"]["initial_digest"]
        base[opp,roll,seat]=p["1m"]["score"]
        d[opp,roll,seat]=p["10m"]["score"]-p["1m"]["score"]
        if "duplicate" in p:
            for f in ("initial_digest","score","decisions","action_digest"):
                assert p["duplicate"][f]==p["1m"][f],(roll,opp,seat,f)
    assert all((r,o,s) in paired for r in range(n) for o in range(7) for s in (0,1))
    rng=np.random.default_rng(651071)
    indices=rng.integers(n,size=(12000,7,n))
    boot=d.mean(axis=2)[np.arange(7)[None,:,None],indices].mean(axis=(1,2))
    return dict(chances=n*7,paired_opportunity_games=n*14,games_per_policy=n*14,total_games=len(cases),
        duplicate_replays=sum("duplicate" in p for p in paired.values()),score_1m=base.mean(),score_10m=(base+d).mean(),
        difference=d.mean(),paired_95=np.quantile(boot,[.025,.975]).tolist(),improved=int((d>0).sum()),declined=int((d<0).sum()),
        per_opponent=[dict(deck=i,score_1m=base[i].mean(),score_10m=(base[i]+d[i]).mean()) for i in range(7)])


def run():
    import hashlib
    torch.set_num_threads(2)
    root=core_root()
    old,=RAW.glob("swb-research-*/results/study-remaining/update-0000128.pt")
    new,=RAW.glob("swb-research-*/results/scale-learn/update-0001221.pt")
    decks=json.loads((root/"data/decks/fixtures.json").read_bytes())
    focus,=[i for i,d in enumerate(decks) if d["class_id"]==3]
    cfg=dict(registered=clock(),focus_deck=decks[focus]["name"],selected_from="exploratory seven-deck sensitivity of already completed arenas",
        seed=93186273,seeds_per_opponent=ROLLOUT_SEEDS,pilot_seats=[0,1],opponents=[d["name"] for d in decks],
        pilots={"1m":sha(old),"10m":sha(new)},frozen_opponent=sha(old),native=sha(root/"python/swb_core.pyd"),
        primary="Difference of Runecraft scores after replacing only the pilot on the same chance, cards, physical seat, and frozen Small 1M opponent. Seven opposing lists have equal weights. Bootstrap each opponent's chance seed together with its two pilot seats and both arms. Freeze the analysis before generating games; selection was exploratory. All policies use greedy legal actions, fresh openings disjoint from prior arenas.")
    atomic_json(RAW/"runecraft-progress-design.json",cfg)
    printed=card_features(json.loads((root/"data/bundle.json").read_bytes()))
    models=[load_weights(p,printed,"cpu")[0] for p in (old,new)]
    cases=[]
    for start in range(0,ROLLOUT_SEEDS,3):
        if time.time()>CUT:break
        jobs=[]
        for roll in range(start,start+3):
            for opp in range(7):
                for seat in range(2):
                    for pilot in (["1m","10m","duplicate"] if opp==roll%7 and seat==roll%2 else ["1m","10m"]):
                        jobs.append(dict(roll=roll,opponent_deck=opp,pilot_seat=seat,pilot=pilot,chance=cfg["seed"]+roll*8191+opp*101))
        e=Matches(cfg["seed"],len(jobs),2,pairs=[(focus,j["opponent_deck"]) if j["pilot_seat"]==0 else (j["opponent_deck"],focus) for j in jobs],
                  seeds=[j["chance"] for j in jobs],observation_version=4)
        target=np.array([j["pilot_seat"] for j in jobs]);later=np.array([j["pilot"]=="10m" for j in jobs])
        histories=[hashlib.sha256() for _ in jobs];alive=np.ones(len(jobs),bool)
        for i,j in enumerate(jobs):
            j["initial_digest"]=hashlib.sha256(e.obs[i].tobytes()+e.mask[i].tobytes()+e.seat[i].tobytes()).hexdigest()
        for step in range(1,2001):
            if not alive.any():break
            if time.time()>CUT:break
            who=e.seat.copy();is_later=later&(who==target)
            actions=e.mask.argmax(1).astype(np.int64)
            for mid,model in enumerate(models):
                ids=np.flatnonzero(alive&(is_later==bool(mid))&(e.mask.sum(1)>1))
                if len(ids):
                    with torch.inference_mode():
                        logits,_=model(torch.from_numpy(e.obs[ids]))
                        actions[ids]=logits.masked_fill(~torch.from_numpy(e.mask[ids]).bool(),-1e9).argmax(1).numpy()
            for i in np.flatnonzero(alive):histories[i].update(bytes([who[i],actions[i]]))
            e.step(actions)
            for i in np.flatnonzero(alive&e.done.astype(bool)):
                s=.5 if e.reward[i]==0 else float((e.reward[i]>0)==(who[i]==target[i]))
                cases.append(dict(jobs[i],score=s,decisions=step,action_digest=histories[i].hexdigest()))
                alive[i]=False
        if alive.any():
            if time.time()<CUT:raise RuntimeError("decision bound exceeded")
            break
        n=start+3
        result=stats(cases,n)
        atomic_json(RAW/"runecraft-progress.json",dict(complete=n==ROLLOUT_SEEDS,results=result,cases=cases,
                    design_sha=sha(RAW/"runecraft-progress-design.json"),finished=clock()))
        print(n,round(result["score_1m"],4),round(result["score_10m"],4),result["paired_95"],flush=True)


if __name__=="__main__":run()
