"""Compare the six privileged forecast cells to actual future draws under forced passes."""
import argparse
import json
from pathlib import Path
import numpy as np
from fusion_constructed import game
from runtime import Matches,core_root,load_engine,sha
from train import atomic_json


def forecast(g,viewer,ids):
    raw=g.observation_oracle(viewer)
    return [[ids[int.from_bytes(raw[b:b+2],"little")] for b in range(o,o+6,2)] for o in (152,158)]


def actual(g):
    w=g.clone_game()
    for _ in range(6):
        assert w.mask()[0] and not w.terminated
        w.step(0)
    result=[]
    for p in (0,1):
        own=json.loads(w.player_information(p))["observed_events"]
        # The common suffix begins at the original event length for each individual seat.
        old=len(json.loads(g.player_information(p))["observed_events"])
        result.append([e["card"] for e in own[old:] if e["owner"]==0 and e["kind"]=="card_drawn"])
    assert all(len(c)==3 for c in result)
    return result


def run(out,strict):
    core=load_engine();root=core_root()
    decks=json.loads((root/"data/decks/fixtures.json").read_bytes())
    ids=[0]+[c["card_id"] for c in json.loads((root/"data/bundle.json").read_bytes())["cards"]]
    records=[];counts=[0,0];rows_correct=0;matched_api=0
    for i,a in enumerate(decks):
        for j,b in enumerate(decks):
            for trial in range(3):
                seed=8903500+53*trial+7*i+j;ds=[a,b];g=game(core,ds,seed)
                batch=Matches(0,1,1,pairs=[(0,1)],seeds=[seed],observation_version=7,deck_definitions=ds)
                for move in (45,45):
                    g.step(move);batch.step(np.array([move],np.int64))
                assert g.mask()==batch.mask[0].tobytes() and g.observation_v7()==batch.obs[0].tobytes() and g.observation_oracle()==batch.oracle[0].tobytes()
                matched_api+=1
                truth=actual(g)
                for viewer in (0,1):
                    pred=forecast(g,viewer,ids);wanted=truth if viewer==0 else truth[::-1]
                    same=[a==b for x,y in zip(pred,wanted) for a,b in zip(x,y)]
                    counts[0]+=sum(same);counts[1]+=len(same);rows_correct+=all(same)
                    if len(records)<4 or (not all(same) and len(records)<15):
                        records.append(dict(seed=seed,classes=[a["class_id"],b["class_id"]],viewer=viewer,forecast=pred,actual=wanted))
    result=dict(binding=sha(core.__file__),native_departures=matched_api,seat_forecasts=matched_api*2,entire_six_correct=rows_correct,
                slots_correct=counts[0],slots_total=counts[1],examples=records,
                scope="Three next draws per player after keep-all on 147 regular openings across the seven decklists; no actions besides pass during the three observed natural draws. References are private card_drawn records of the player actually drawing. Oracle is checked only offline. Actor features and the training value head never receive this buffer.")
    atomic_json(out,result)
    if strict:assert counts[0]==counts[1] and rows_correct==294


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--strict",action="store_true")
    args=p.parse_args();run(args.out,args.strict)
