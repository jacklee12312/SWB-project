"""Explain the first physically illegal saved command on the 10M migration dry run."""
import argparse
import json
from pathlib import Path
import torch
from fusion_constructed import game
from runtime import core_root,deck_pairs,load_engine,sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


def run(tag):
    core=load_engine();source=json.loads((RAW/"resume-10m-migration.json").read_bytes())
    cp,=RAW.glob("swb-research-*/results/scale-learn/update-0001221.pt")
    state=torch.load(cp,map_location="cpu",weights_only=False)
    ds=json.loads((core_root()/"data/decks/fixtures.json").read_bytes());pairs=deck_pairs(512,ds)
    cases=[]
    for failure in source["illegal_prefixes"]:
        idx=failure["slot"];seed=state["env"]["seeds"][idx];a,b=pairs[idx];g=game(core,[ds[a],ds[b]],seed);frames=[]
        for t,action in enumerate(state["env"]["actions"][idx][:failure["step"]+1]):
            seat=g.decision_player;v=json.loads(g.player_information(seat));legal=g.legal_actions()
            def side(p):
                pieces=[{k:c[k] for k in ("card","atk","hp","health","evolved","super_evolved","abilities","cannot_attack","can_attack","status","flags") if k in c} for c in p["board"]]
                return dict(hp=p["hp"],pp=p["pp"],board=pieces,hand_count=p["hand_count"],deck_count=p["deck_count"])
            details=json.loads(core.describe_action(g,action)) if action in legal else None
            rows={o:side(v[o]) for o in ("self","opponent")}
            frames.append(dict(step=t,action=action,pov=seat,legal=legal,description=details,**rows))
            if action not in legal:break
            g.step(action)
        cases.append(dict(slot=idx,seed=seed,matchup=[ds[a]["name"],ds[b]["name"]],frames=frames))
    atomic_json(RAW/f"resume-10m-witness-{tag}.json",dict(native=sha(core.__file__),cases=cases))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");run(p.parse_args().tag)
