"""Compare all planner inputs and actions under hidden-world changes; check normal-game execution."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from natural_tactics import normal
from public_search import PublicSearch
from runtime import core_root,load_engine
from train import atomic_json


def run(out):
    core=load_engine();root=core_root()
    decks=json.loads((root/"data/decks/fixtures.json").read_bytes())
    bundle=json.loads((root/"data/bundle.json").read_bytes())
    bot=PublicSearch(core,bundle,decks)
    count=Counter()
    for i,d in enumerate(decks):
        for j,e in enumerate(decks):
            own,enemy=d["card_ids"],e["card_ids"]
            variants=((enemy[:4],enemy[4:]),(enemy[-4:],list(reversed(enemy[:-4]))))
            seen=[]
            for hand,pile in variants:
                s={"turn":9,"seed":93181,"me":{"class_id":d["class_id"],"pp":5,"max_pp":5,
                   "hand":own[:4],"deck":own[4:],"deck_list":sorted(own),"board":[{"card":10002120,"atk":4,"hp":7,"can_attack":True}]},
                   "opp":{"class_id":e["class_id"],"hp":9,"hand":hand,"deck":pile}}
                g=core.scenario(json.dumps(s));g.set_pov_recording(True)
                p=json.loads(g.player_information(0));obs=g.observation_v6();mask=g.mask()
                move,kind=bot.move(p,np.frombuffer(obs,np.uint8),g.legal_actions(),np.random.default_rng(8143))
                seen.append((p,obs,mask,bot.projection(p,13),move,kind,g.observation_v6(1)))
            assert seen[0][:-1]==seen[1][:-1]
            count["identical_input_projection_and_move"]+=1
            if seen[0][-1]!=seen[1][-1]:
                count["owner_positive"]+=1
    assert count["owner_positive"]==49
    for i in range(7):
        g=normal(core,decks,i,(i+2)%7,3081167+i)
        rng=np.random.default_rng(1317+i)
        for _ in range(500):
            if g.terminated:
                break
            p=json.loads(g.player_information(g.decision_player))
            o=np.frombuffer(g.observation_v6(),np.uint8)
            a,kind=bot.move(p,o,g.legal_actions(),rng)
            assert g.mask()[a]
            count[kind]+=1;g.step(a)
        count["finished_games"]+=g.terminated
    assert count["finished_games"]==7 and count["search"]>0
    atomic_json(out,dict(counts=dict(count),configuration=dict(worlds=2,beam=4,max_depth=5,nodes=80,
                        reply=False,lethal_budget=80),scope="Only audit/v6/legal candidates, fixed training deck pool and policy RNG cross the opponent boundary. The native Teacher receives a newly materialized public approximation. The test covers 49 hidden-world pairs and seven ordinary games."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True)
    run(p.parse_args().out)
