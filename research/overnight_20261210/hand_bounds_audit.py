"""Verify every guaranteed identity against private owner labels, independently of the policy."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from natural_tactics import normal
from runtime import core_root,load_engine
from scripted import board_move
from train import atomic_json


def run(out,trials):
    core=load_engine();root=core_root()
    decks=json.loads((root/"data/decks/fixtures.json").read_bytes())
    ids=[0]+[c["card_id"] for c in json.loads((root/"data/bundle.json").read_bytes())["cards"]]
    counts=Counter()
    for style in ("uniform","board"):
        for t in range(trials):
            for i in range(7):
                for j in range(7):
                    seed=49011307+10007*t+i*101+j+(191001 if style=="board" else 0)
                    g=normal(core,decks,i,j,seed);rng=np.random.default_rng(seed+79)
                    for step in range(2000):
                        # Owner views are labels only; the behavior policy uses one actor observation below.
                        if step%4==0 or g.terminated:
                            views=[json.loads(g.player_information(p)) for p in (0,1)]
                            for p,v in enumerate(views):
                                label=Counter(x["card"] for x in views[1-p]["self"]["hand"])
                                reported=Counter(v["known_enemy_hand"])
                                encoded=Counter(ids[k] for k in np.frombuffer(g.observation_v6(p)[1024:1042],dtype="<u2") if k)
                                assert reported==encoded and not reported-label,(seed,step,p,reported,label)
                                counts["observer_hands"]+=1;counts["with_known"]+=bool(reported)
                                counts["guaranteed_cards"]+=reported.total()
                                counts["exact_multiset"]+=label==reported
                        if g.terminated:break
                        legal=g.legal_actions()
                        if style=="board":
                            action=board_move(np.frombuffer(g.observation_v6(),np.uint8),legal,rng)
                        else:action=int(rng.choice(legal))
                        g.step(action);counts["decisions"]+=1
                    assert g.terminated,(seed,style)
                    counts["games"]+=1
    atomic_json(out,dict(counts=dict(counts),sample_period=4,seven_constructed=True,negative_lower_bound_violations=0,packed_audit_mismatches=0,
        scope="Both observers every fourth decision and at terminal; true private hands queried only after sampling for verification. Exact_multiset includes empty hands."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--trials",type=int,default=4)
    arg=p.parse_args();run(arg.out,arg.trials)
