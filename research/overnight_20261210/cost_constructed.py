"""Generate both underlying Mary costs through legal card play in real 40-card Dragoncraft matches."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from cost_horizon import MARY
from fusion_information import actions
from runtime import Matches,core_root,load_engine,sha
from train import atomic_json

PHOENIX=10244120
DISCOUNT=10243310
THREE=10101120


def decks(root):
    ordinary=json.loads((root/"data/decks/fixtures.json").read_bytes())
    bundle=json.loads((root/"data/bundle.json").read_bytes());by={c["card_id"]:c for c in bundle["cards"]}
    dragon=next(d for d in ordinary if d["class_id"]==4)
    keep=[x for x in dragon["card_ids"] if x not in (MARY,PHOENIX,DISCOUNT,THREE)]
    pack=[c for c in (MARY,PHOENIX,DISCOUNT,THREE) for _ in range(3)]+keep[:28]
    assert len(pack)==40 and max(Counter(pack).values())<=3
    assert all(by[c]["is_collectible"] and by[c]["class_id"] in (0,4) for c in pack)
    return [dict(name="Dragoncraft cost provenance",card_ids=pack,class_id=4),ordinary[5]]


def start(core,lists,seed):
    d,q=lists;g=core.Game(d["card_ids"],4,q["card_ids"],q["class_id"],seed);g.set_pov_recording(True);g.reset(seed)
    return g


def field(action):
    return action.get("card") or action.get("card_id")


def find_path(core,lists,seed,mode):
    g=start(core,lists,seed);prefix=[];coupon=False;inferred=None;sup=None
    for t in range(170):
        if g.terminated:return None
        actor=g.decision_player;view=json.loads(g.player_information(0));me=view["self"]
        aa=actions(core,g);choices=dict(aa)
        if t<2:
            a=45 if g.mask()[45] else None
        elif actor==1:
            a=0 if g.mask()[0] else min(choices)
        elif sup is not None:
            seen=me["hand"][inferred]
            if not any(m[0]=="set" and m[1]==0 and m[2]=="until_end_of_turn" for m in seen["cost_modifiers"]):return None
            assert seen["cost"]==0
            a=0
            if a not in choices:return None
            prefix.append(a);g.step(a)
            after=json.loads(g.player_information(0))["self"]["hand"][inferred]
            assert after["cost"]==(0 if mode=="subtract" else 1)
            return dict(seed=seed,mode=mode,prefix=prefix,super_evolution_at=sup,hand_slot=inferred,at_zero=seen,after_end=after)
        elif view["pending"] is not None:
            found=next((a for a,d in aa if ((d.get("option") or {}).get("target") or {}).get("card")==MARY),None)
            a=found if found is not None else min(choices)
        else:
            def play(card):
                return next((a for a,d in aa if d.get("type")=="play" and field(d)==card and d.get("mode","normal")=="normal"),None)
            wanted=next((i for i,slot in enumerate(me["hand"]) if slot["card"]==MARY and
                any(m[0]==("subtract" if mode=="subtract" else "halve_round_up") and m[2]=="permanent" for m in slot["cost_modifiers"])
                and slot["cost"]==(0 if mode=="subtract" else 1)),None)
            evolution=next((a for a,d in aa if d.get("type")=="super_evolve" and field(d)==THREE),None)
            if evolution is None:
                for a0,d in aa:
                    if d.get("type")=="super_evolve":
                        slot=(d.get("source") or {}).get("slot",d.get("slot",a0-106))
                        if 0<=slot<len(me["board"]) and me["board"][slot]["card"]==THREE:evolution=a0;break
            if wanted is not None and evolution is not None:
                inferred=wanted;sup=len(prefix);a=evolution
            elif play(THREE) is not None and len(me["board"])<3 and not any(u["card"]==THREE for u in me["board"]):a=play(THREE)
            elif not coupon and mode=="subtract" and any(s["card"]==MARY for s in me["hand"]) and play(DISCOUNT) is not None:
                a=play(DISCOUNT);coupon=True
            elif not coupon and mode=="half" and play(PHOENIX) is not None:
                a=play(PHOENIX);coupon=True
            elif mode=="half" and len(me["hand"])>=7 and len(me["board"])<4:
                expend=next((a for a,d in aa if d.get("type")=="play" and field(d) not in (PHOENIX,THREE,DISCOUNT) and
                             not(field(d)==MARY and wanted is not None)),None)
                a=expend if expend is not None else 0
            else:a=0
        if a is None or not g.mask()[a]:return None
        g.step(a);prefix.append(a)
    return None


def verify(core,lists,case):
    g=start(core,lists,case["seed"]);b=Matches(0,1,1,pairs=[(0,1)],seeds=[case["seed"]],deck_definitions=lists,observation_version=6)
    at=None
    for t,a in enumerate(case["prefix"]):
        assert g.observation_v6()==b.obs[0].tobytes() and g.mask()==b.mask[0].tobytes() and g.decision_player==b.seat[0] and g.mask()[a]
        if t==case["super_evolution_at"]+1:
            pos=1152+case["hand_slot"]*12
            at=list(b.obs[0,pos+10:pos+12].astype(int))
        reward,done,trunc=g.step(a);b.step(np.array([a],np.int64))
        assert reward==b.reward[0] and bool(done or trunc)==bool(b.done[0])
    assert at is not None
    return [int(i) for i in at]


def main(out,count):
    core=load_engine();root=core_root();lists=decks(root);records=[]
    for mode in ("subtract","half"):
        hits=0
        for seed in range(7811713,7812713):
            case=find_path(core,lists,seed,mode)
            if case is None:continue
            case["packed_forecast_at_zero"]=verify(core,lists,case);records.append(case);hits+=1
            if hits>=count:break
        assert hits==count,(mode,hits)
    atomic_json(out,dict(cases=records,decks=lists,per_origin=count,native_binding=sha(root/"python/swb_core.pyd"),
        scope="Different real Dragoncraft matches certify the two permanent costs by normal constructed play, original card effects and both native APIs. They are not claimed to have identical full observations; the separate matched imported fixture isolates that collision."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--count",type=int,default=4)
    arg=p.parse_args();main(arg.out,arg.count)
