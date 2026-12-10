"""Reach a secret-material ambiguity by legal play from two ordinary 40-card decks on both native entry points."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from fusion_information import actions
from runtime import Matches, core_root, load_engine
from train import atomic_json

FUSER, SPELL, FAIRY=10213310,10111310,90011110


def decks_and_classes():
    root=core_root()
    decks=json.loads((root/"data/decks/fixtures.json").read_bytes())
    cards={c["card_id"]:c for c in json.loads((root/"data/bundle.json").read_bytes())["cards"]}
    forest=dict(next(d for d in decks if d["class_id"]==1))
    # Replace two triplets in a validated training deck; retain class and 40-card constraints.
    swapped=[k for k,v in sorted(Counter(forest["card_ids"]).items()) if v==3][:2]
    assert len(swapped)==2 and FUSER not in forest["card_ids"] and SPELL not in forest["card_ids"]
    replace=dict(zip(swapped,(FUSER,SPELL)))
    forest["card_ids"]=[replace.get(c,c) for c in forest["card_ids"]]
    assert len(forest["card_ids"])==40 and max(Counter(forest["card_ids"]).values())==3
    assert all(cards[c]["is_collectible"] and cards[c]["class_id"] in (0,1) for c in forest["card_ids"])
    return [forest,next(d for d in decks if d["class_id"]==3)],cards


def game(core,decks,seed):
    a,b=decks
    g=core.Game(a["card_ids"],a["class_id"],b["card_ids"],b["class_id"],seed)
    g.set_pov_recording(True);g.reset(seed)
    return g


def choose(core,g,predicate):
    return next((a for a,d in actions(core,g) if predicate(d)),None)


def setup(core,decks,cards,seed):
    g=game(core,decks,seed);prefix=[]
    def apply(a):
        assert a is not None and g.mask()[a]
        g.step(a);prefix.append(a)
    for _ in range(2):
        apply(45)
    for _ in range(8):
        if g.terminated:return None
        if g.decision_player==0:
            view=json.loads(g.player_information(0))
            hand=[c["card"] for c in view["self"]["hand"]]
            if FUSER not in hand or SPELL not in hand or len(hand)>7:return None
            unknown=next((c for c in hand if cards[c]["class_id"]==1 and c not in (FUSER,SPELL,FAIRY)),None)
            spell=choose(core,g,lambda d:d["type"]=="play" and d.get("card")==SPELL)
            if unknown and spell is not None:
                apply(spell);apply(choose(core,g,lambda d:d["type"]=="begin_fusion" and d["card"]==FUSER))
                branches=[]
                for target in (FAIRY,unknown):
                    child=g.clone_game()
                    pick=choose(core,child,lambda d:((d.get("option") or {}).get("target") or {}).get("card")==target)
                    if pick is None:return None
                    child.step(pick)
                    confirm=choose(core,child,lambda d:(d.get("option") or {}).get("option_id")=="fusion:confirm")
                    if confirm is None:return None
                    branches.append([pick,confirm,0])
                return prefix,branches,unknown
        apply(0)
    return None


def replay(core,decks,seed,prefix):
    g=game(core,decks,seed)
    batch=Matches(0,1,1,pairs=[(0,1)],seeds=[seed],deck_definitions=decks,observation_version=6)
    for a in prefix:
        assert g.mask()==batch.mask[0].tobytes() and bytes(g.observation_v6())==batch.obs[0].tobytes()
        assert int(batch.seat[0])==g.decision_player and batch.mask[0,a]
        g.step(a);batch.step(np.array([a],np.int64))
    assert g.decision_player==batch.seat[0]==1
    assert bytes(g.observation_v6())==batch.obs[0].tobytes() and g.mask()==batch.mask[0].tobytes()
    return json.loads(g.player_information(1)),bytes(g.observation_v6()),g.mask(),json.loads(g.player_information(0))["self"]["hand"]


def run(out,count):
    core=load_engine();decks,cards=decks_and_classes();cases=[]
    for seed in range(7101000,7102000):
        result=setup(core,decks,cards,seed)
        if result is None:continue
        prefix,branches,unknown=result
        u,v=[replay(core,decks,seed,prefix+branch) for branch in branches]
        assert u[0]["observed_events"]==v[0]["observed_events"] and u[2]==v[2] and u[3]!=v[3]
        cases.append(dict(seed=seed,common=prefix,private_branches=branches,unknown_material=unknown,
                          observer_audit_equal=u[0]==v[0],observer_packed_equal=u[1]==v[1],both_native_entry_points_agree=True,
                          known_if_fairy=u[0]["known_enemy_hand"],known_if_other=v[0]["known_enemy_hand"]))
        if len(cases)==count:break
    assert len(cases)==count
    atomic_json(out,dict(cases=cases,paired_histories=len(cases),same_full_observer=sum(c["observer_audit_equal"] and c["observer_packed_equal"] for c in cases),
        decks=decks,mechanic="妖精召集令 generates two public Fairies. 花园的指引 secretly consumes one Fairy or a private eligible Forestcraft card. The observer is guaranteed at least one Fairy and the named fuser in both histories."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--count",type=int,default=8)
    arg=p.parse_args();run(arg.out,arg.count)
