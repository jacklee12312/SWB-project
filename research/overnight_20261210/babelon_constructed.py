"""Play two Cities of Babelon from an ordinary shuffled 40-card Nightmare deck."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from babelon_memory import CITY
from fusion_constructed import choose,game
from runtime import Matches,core_root,load_engine,sha
from train import atomic_json


def run(out,count):
    core=load_engine();root=core_root()
    fixtures=json.loads((root/"data/decks/fixtures.json").read_bytes())
    original=next(d for d in fixtures if d["class_id"]==5)
    mine=dict(original,card_ids=list(original["card_ids"]))
    assert mine["card_ids"].count(CITY)==1 and mine["card_ids"].count(10351110)==3
    mine["card_ids"][mine["card_ids"].index(10351110)]=CITY
    assert len(mine["card_ids"])==40 and max(Counter(mine["card_ids"]).values())<=3
    decks=[mine,next(d for d in fixtures if d["class_id"]==4)]
    def replay(seed,cmds):
        g=game(core,decks,seed)
        b=Matches(0,1,1,pairs=[(0,1)],seeds=[seed],observation_version=8,deck_definitions=decks)
        for cmd in cmds:
            assert g.decision_player==b.seat[0] and g.mask()==b.mask[0].tobytes() and g.observation_v8()==b.obs[0].tobytes()
            assert g.mask()[cmd];r,d,c=g.step(cmd);b.step(np.array([cmd],np.int64))
            assert r==b.reward[0] and (d or c)==bool(b.done[0])
        assert g.observation_v8()==b.obs[0].tobytes()
        return g
    def advance(g,cmds,a):
        assert a is not None and g.mask()[a];g.step(a);cmds.append(a)
    def extend(g,cmds,slot):
        advance(g,cmds,choose(core,g,lambda d:d["type"]=="activate" and d["board_slot"]==slot))
        advance(g,cmds,choose(core,g,lambda d:(t:=((d.get("option") or {}).get("target") or {})).get("card") not in (None,CITY) and t.get("zone")=="hand"))
    def place(g,cmds):
        advance(g,cmds,choose(core,g,lambda d:d["type"]=="play" and d["card"]==CITY))
    rows=[]
    for seed in range(78125200,78125700):
        g=game(core,decks,seed);prefix=[]
        for _ in range(2):advance(g,prefix,45)
        for t in range(22):
            if g.decision_player==0:
                s=json.loads(g.player_information(0))["self"]
                if s["pp"]>=2 and sum(c["card"]==CITY for c in s["hand"])==2:break
                if len(s["hand"])>=9:break
            advance(g,prefix,0)
        else:continue
        if not (g.decision_player==0 and s["pp"]>=2 and sum(c["card"]==CITY for c in s["hand"])==2):continue
        place(g,prefix);extend(g,prefix,0);advance(g,prefix,0);advance(g,prefix,0);place(g,prefix)
        branches=[];observations=[]
        for slot in (0,1):
            w=g.clone_game();commands=[];extend(w,commands,slot);advance(w,commands,0);advance(w,commands,0)
            audit=json.loads(w.player_information(0));observer=json.loads(w.player_information(1))
            own=audit["self"]["board"];opp=observer["opponent"]["board"]
            assert len(own)==1 and own==opp and own[0]["card"]==CITY
            period=own[0]["public_form_history"]["public_periods"][0][1]
            before=[audit["self"]["hp"],audit["opponent"]["hp"]]
            observations.append(w.observation_v8(1))
            advance(w,commands,0);final=json.loads(w.player_information(0))
            proof=replay(seed,prefix+commands)
            assert proof.player_information(0)==w.player_information(0)
            branches.append(dict(slot=slot,commands=commands,period=period,hp_before=before,
                hp_after=[final["self"]["hp"],final["opponent"]["hp"]],remaining=len(final["self"]["board"])))
        assert [r["period"] for r in branches]==[2,1] and [r["remaining"] for r in branches]==[0,1]
        assert branches[0]["hp_before"]==branches[1]["hp_before"]
        assert branches[0]["hp_after"][1]+2==branches[1]["hp_after"][1]
        rows.append(dict(seed=seed,common=prefix,branches=branches,
            spectator_v7_same=observations[0][:3060]==observations[1][:3060],
            spectator_v8_differences=[i for i,(a,b) in enumerate(zip(*observations)) if a!=b]))
        if len(rows)==count:break
    assert len(rows)==count
    atomic_json(out,dict(binding=sha(core.__file__),decks=decks,replaced=10351110,added=CITY,cases=rows,
        scope="Standard mulligans, original Nightmare with one of three 10351110 replaced by a second neutral City. Cooperative Dragon passes. Both branches matched at every step to BatchEnv. The two remaining Cities have different turn-end outcomes without injected history or terminal health. This proves reachability, not frequency."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--count",type=int,default=12)
    a=p.parse_args();run(a.out,a.count)
