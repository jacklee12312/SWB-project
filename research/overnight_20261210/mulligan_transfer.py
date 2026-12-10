"""Test a frozen opening intervention after changing both the continuation policy and the chance seeds."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from evaluate import load_weights, observation_width
from model import card_features
from mulligan_ranker import OpeningFeatures
from mulligan_results import resampling
from runtime import Matches, core_root, sha
from scripted import board_move
from train import atomic_json


def schedule(repeats, seed):
    return [(roll, own, opp, seat, seed+roll*11171+own*811+opp*17)
            for roll in range(repeats) for own in range(7) for opp in range(7) for seat in (0,1)]


def run(checkpoint, ridge, out, repeats=6, batch=32, seed=18361291):
    torch.set_num_threads(2)
    root=core_root()
    bundle=json.loads((root/"data/bundle.json").read_bytes())
    decks=json.loads((root/"data/decks/fixtures.json").read_bytes())
    features=OpeningFeatures(bundle,decks)
    trained=json.loads(ridge.read_bytes())
    path=ridge.parent/trained["weight_file"]
    assert sha(path)==trained["weight_sha"] and sha(checkpoint)==trained["checkpoint_sha"]
    with np.load(path) as f:
        weights=f["weights"]
    model,_=load_weights(checkpoint,card_features(bundle),"cpu")
    jobs=schedule(repeats,seed)
    written=[]
    start=time.monotonic()
    for offset in range(0,len(jobs),batch):
        group=jobs[offset:offset+batch]
        twins=[x for x in group for _ in range(2)]
        n=len(twins)
        pairs=[(own,opp) if seat==0 else (opp,own) for _,own,opp,seat,_ in twins]
        chance=[r[-1] for r in twins]
        seats=np.array([r[3] for r in twins])
        env=Matches(seed,n,2,pairs=pairs,seeds=chance,observation_version=6)
        rng=[np.random.default_rng(s+9107) for s in chance]
        active=np.ones(n,bool)
        root_move=np.full(n,-1)
        score=np.full(n,np.nan)
        steps=np.zeros(n,int)
        for step in range(1,2001):
            if not active.any():break
            actors=env.seat.copy()
            actions=env.mask.argmax(1).astype(np.int64)
            ours=active&(actors==seats)
            which=np.flatnonzero(ours)
            if which.size:
                with torch.inference_mode():
                    logits,_=model(torch.from_numpy(env.obs[which,:observation_width(model)]))
                    actions[which]=logits.masked_fill(~torch.from_numpy(env.mask[which]).bool(),-1e9).argmax(1).numpy()
            opening=np.flatnonzero(ours&((env.obs[:,978]&1)!=0))
            if opening.size:
                assert np.all(root_move[opening]==-1) and np.all(env.mask[opening,45:61])
                special=opening[opening%2==1]
                if special.size:
                    actions[special]=45+(features.build(env.obs[special])@weights).argmax(1)
                root_move[opening]=actions[opening]
            for i in np.flatnonzero(active&~ours):
                actions[i]=board_move(env.obs[i],np.flatnonzero(env.mask[i]),rng[i])
            env.step(actions)
            ended=active&env.done.astype(bool)
            score[ended]=np.where(env.reward[ended]==0,.5,((env.reward[ended]>0)==(actors[ended]==seats[ended])).astype(float))
            steps[ended]=step
            active[ended]=False
        assert not active.any() and np.all(root_move>=45) and np.all(np.isfinite(score))
        for j,(roll,own,opp,seat,s) in enumerate(group):
            a,b=2*j,2*j+1
            if root_move[a]==root_move[b]:
                assert steps[a]==steps[b] and score[a]==score[b],(roll,own,opp,seat)
            written.append(dict(roll=roll,own=own,opponent=opp,seat=seat,seed=s,
                                small_action=int(root_move[a]),ridge_action=int(root_move[b]),small_score=score[a],
                                ridge_score=score[b],small_steps=int(steps[a]),ridge_steps=int(steps[b])))
        print("finished",len(written),"of",len(jobs),"paired openings",flush=True)
    x={k:np.array([r[k] for r in written]) for k in written[0]}
    delta=x["ridge_score"]-x["small_score"]
    equal=x["ridge_action"]==x["small_action"]
    atomic_json(out,dict(openings=len(written),full_games=len(written)*2,native_decisions=int((x["ridge_steps"]+x["small_steps"]).sum()),
                         equal_opening_actions=int(equal.sum()),different_opening_actions=int((~equal).sum()),ridge_score=float(x["ridge_score"].mean()),
                         small_score=float(x["small_score"].mean()),delta=float(delta.mean()),paired_95=resampling(delta,x["own"],x["opponent"],x["seed"]),
                         by_own_deck={str(k):float(delta[x["own"]==k].mean()) for k in range(7)},cases=written,seconds=time.monotonic()-start,
                         checkpoint_sha=sha(checkpoint),weight_sha=sha(path),binding=sha(root/"python/swb_core.pyd"),board_sha=sha(Path(__file__).with_name("scripted.py")),
                         scope="Independent chance seeds. Match all ordered fixture pairs and both seats. In each twin pair, change the acting player's first four-card replacement only. Both twins then deploy the same greedy Small 10M vs the same board opponent. Identical first actions are required to yield identical length and terminal reward. Score counts a draw as one half. Bootstrap stratifies the ordered deck pair and resamples both seats together."))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--checkpoint",required=True,type=Path)
    parser.add_argument("--ridge",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--repeats",type=int,default=6)
    parser.add_argument("--batch",type=int,default=32)
    args=parser.parse_args()
    run(args.checkpoint,args.ridge,args.out,args.repeats,args.batch)
