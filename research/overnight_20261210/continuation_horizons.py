"""Verify the step of the first native win for every legal frozen-continuation branch."""
from collections import Counter
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from continuation_labels import Greedy
from evaluate import load_weights
from fusion_constructed import game
from model import card_features
from runtime import core_root, load_engine, sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


def run(split):
    torch.set_num_threads(2)
    core=load_engine();root=core_root()
    bank=json.loads((RAW/f"continuation-{split}.json").read_bytes())
    assert bank["binding"]==sha(core.__file__)
    fixtures=json.loads((root/"data/decks/fixtures.json").read_bytes())
    parent,=RAW.glob("swb-research-*/results/scale-learn/update-0001221.pt")
    assert sha(parent)==bank["parent"]
    net,_=load_weights(parent,card_features(json.loads((root/"data/bundle.json").read_bytes())),"cpu")
    actor=Greedy(net)
    roots=[]
    for behavior in ("uniform","board"):
        rows=json.loads((RAW/f"continuation-bank-{split}-{behavior}.json").read_bytes())["cases"]
        roots.extend(r|dict(behavior=behavior) for r in rows)
    with np.load(RAW/f"continuation-{split}.npz") as d:
        labels={key:d[key].copy() for key in ("q","qstable","exist","parent_action","mask","obs")}
    times=np.full(labels["q"].shape,-2,np.int8);seen=Counter()
    for start in range(0,len(roots),12):
        pending=[];originals=[]
        for idx in range(start,min(start+12,len(roots))):
            r=roots[idx];assert bank["cases"][idx]["seed"]==r["seed"]
            w=game(core,[fixtures[r["own"]],fixtures[r["opponent"]]],r["seed"])
            for a in r["prefix"]:assert w.mask()[a];w.step(a)
            assert r["actor"]==w.decision_player and w.observation_v8()==labels["obs"][idx].tobytes()
            assert w.mask()==labels["mask"][idx].tobytes()
            originals.append(w)
            for action in w.legal_actions():pending.append((idx,action,w.clone_game(),action))
        assert actor.choices(originals)==labels["parent_action"][start:start+len(originals)].tolist()
        for t in range(1,9):
            later=[]
            for i,a,w,move in pending:
                _,done,cut=w.step(move);seen["transitions"]+=1
                if done or cut or move==0 or w.decision_player!=roots[i]["actor"] or t==8:
                    times[i,a]=t if w.winner==roots[i]["actor"] else 0
                else:later.append((i,a,w))
            if not later:break
            chosen=actor.choices([w for _,_,w in later])
            pending=[(*v,a) for v,a in zip(later,chosen)]
        actor.chunks.clear()
    assert np.array_equal(times>0,labels["q"]==1)
    assert np.array_equal(times>=0,labels["mask"].astype(bool))
    short=(times>0)&(times<=4);active=labels["parent_action"];at=np.arange(len(active))
    assert not (short&(labels["exist"]==0)).any()
    out=RAW/f"continuation-timing-{split}.npz"
    np.savez_compressed(out,first_win_command=times)
    by_depth={str(t):int((times==t).sum()) for t in range(1,9)}
    return dict(source=bank["dataset"],times_sha=sha(out),binding=bank["binding"],roots=len(roots),legal_actions=int((times>=0).sum()),
                original_eight_step_labels_exact=True,actual_wins_at_depth=by_depth,
                search_unknown_but_parent_wins_in_four=int((short&(labels["exist"]==-1)).sum()),
                parent_wins_within_four=int(short[at,active].sum()),one_action_biggest_within_four=int(short.any(1).sum()),**seen)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split",choices=("train","development","heldout"));s=p.parse_args().split
    atomic_json(RAW/f"continuation-timing-{s}.json",run(s))
