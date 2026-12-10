"""Use two actual fixture cards and normal turns to compare the health after two combats."""
import argparse
import json
from pathlib import Path
import numpy as np

from fusion_information import actions
from natural_tactics import normal
from runtime import Matches, core_root, load_engine, sha
from train import atomic_json

LYRIA=10403120
MICHELLE=10813110


def state(game):
    view=json.loads(game.player_information(0))
    return next((dict(hp=u["hp"],charge=u["barrier"],keyword="屏障" in u["keywords"])
                 for u in view["self"]["board"] if u["card"]==LYRIA),None)


def replay(core,decks,seed):
    game=normal(core,decks,1,6,seed)
    trace=[]
    points={}
    turns=set()
    for t in range(100):
        if game.terminated:return None
        actor=game.decision_player
        obs=np.frombuffer(game.observation_v6(actor),np.uint8)
        aa=actions(core,game);moves=dict(aa)
        me=json.loads(game.player_information(actor))["self"]
        if t<2:
            a=45
        elif not game.mask()[0]:
            a=min(moves)
        elif actor==1:
            # Present one lasting target for both attacks. The opponent passes thereafter.
            if me["board"]:a=0
            else:
                a=next((a for a,z in aa if z["type"]=="play" and 1<=a<=9 and
                        obs[32+(a-1)*8+3]>=1 and obs[32+(a-1)*8+4]>=3 and obs[32+(a-1)*8+5]&1),0)
        elif "grant" in points:
            mine=me["board"]
            slot=next((s for s,u in enumerate(mine) if u["card"]==LYRIA),None)
            if slot is None:return None
            options=[a for a in moves if 10<=a<40 and (a-10)//6==slot and (a-10)%6>0]
            if not options:a=0
            else:
                enemy=json.loads(game.player_information(actor))["opponent"]["board"]
                a=next((i for i in options if enemy[(i-10)%6-1].get("attack",0)>0 and enemy[(i-10)%6-1].get("hp",0)>=2),0)
                if a:
                    trace.append(a)
                    game.step(a)
                    label="hit1" if "hit1" not in points else "hit2"
                    turns.add(me["turns_started"]);points[label]=dict(at=len(trace),after=state(game))
                    if label=="hit2":
                        assert len(turns)==2
                        return dict(seed=seed,actions=trace,points=points)
                    continue
        else:
            body=state(game)
            desired=MICHELLE if body else LYRIA
            # Both cards come from the original Forestcraft list. At 7 PP Lyria may be enhanced.
            a=next((i for i,d in aa if d["type"]=="play" and (d.get("card") or d.get("card_id"))==desired
                    and d.get("mode","normal")=="normal"),0)
            if a:
                trace.append(a);game.step(a)
                if desired==MICHELLE:
                    if not body or body["charge"]!=1:return None
                    points["grant"]=dict(at=len(trace),before=body,after=state(game))
                continue
        if a not in moves:return None
        trace.append(a);game.step(a)
    return None


def batch_check(core,decks,row):
    g=normal(core,decks,1,6,row["seed"])
    env=Matches(row["seed"],1,1,pairs=[(1,6)],seeds=[row["seed"]],observation_version=6)
    for a in row["actions"]:
        assert g.decision_player==env.seat[0] and g.mask()==env.mask[0].tobytes()
        assert g.observation_v6()==env.obs[0].tobytes() and g.mask()[a]
        reward,done,cut=g.step(a);env.step(np.array([a],dtype=np.int64))
        assert (done or cut)==bool(env.done[0]) and float(reward)==env.reward[0]
    assert g.observation_v6()==env.obs[0].tobytes()


def run(out,count):
    root=core_root();core=load_engine()
    decks=json.loads((root/"data/decks/fixtures.json").read_bytes())
    rows=[]
    for seed in range(191711,193711):
        row=replay(core,decks,seed)
        if row:
            batch_check(core,decks,row);rows.append(row)
            if len(rows)==count:break
    assert len(rows)==count
    atomic_json(out,dict(cases=rows,binding=sha(root/"python/swb_core.pyd"),deck_sha=sha(root/"data/decks/fixtures.json"),
        tested_rule="A ready Barrier negates one damage event. When already active, a second grant does not give a second prevention. On consuming it, Barrier is lost; another later grant can re-arm it.",
        classes=[decks[i]["name"] for i in (1,6)],scope="Unmodified legal Forestcraft and Swordcraft fixtures, normal game reset and opening mulligans. Play printed Lyria, then Michelle on a later or the same turn, and attack with Lyria on two turns. Validate actions, active views, masks and rewards for both native entry points."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True,type=Path);p.add_argument("--count",type=int,default=8)
    a=p.parse_args();run(a.out,a.count)
