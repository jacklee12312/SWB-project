"""Measure the successive public City phases in ordinary archived games from four behaviors."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import numpy as np
from babelon_memory import CITY
from barrier_exposure import digest
from natural_tactics import normal
from runtime import core_root,load_engine,sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


def source(name):
    if name in ("uniform","board"):
        path=RAW/f"barrier-rules64-{name}.npz"
        with np.load(path) as z:cases,steps=z["cases"],z["steps"]
        offset=0;games=[]
        for row in cases:
            batch=steps[offset:offset+row["length"]];offset+=int(row["length"])
            games.append(dict(own=int(row["own"]),opp=int(row["opp"]),seed=int(row["seed"]),
                    actions=batch["action"],masks=batch["mask"],actors=batch["actor"],score=float(row["score"]),truncated=bool(row["cut"])))
        assert offset==len(steps)
        return path,games
    path=RAW/f"recipe-{name}-exposure.json"
    return (path,json.loads(path.read_bytes())["games"]) if path.exists() else (path,None)


def run():
    core=load_engine();root=core_root()
    decks=json.loads((root/"data/decks/fixtures.json").read_bytes())
    cards=json.loads((root/"data/bundle.json").read_bytes())["cards"]
    code=1+next(i for i,c in enumerate(cards) if c["card_id"]==CITY)
    runs={}
    for name in ("uniform","board","small4m","small10m"):
        path,games=source(name)
        if games is None:continue
        counts=Counter();opportunities=defaultdict(set);decision_count=0;examples=[]
        for row in games:
            seed=row["seed"];g=normal(core,decks,row["own"],row["opp"],seed)
            def seen(tag):
                counts[tag]+=1;opportunities[tag].add(seed)
            if any(CITY in decks[row[k]]["card_ids"] for k in ("own","opp")):seen("either_deck_includes_city")
            for index,command in enumerate(row["actions"]):
                decision_count+=1;move=int(command);actor=g.decision_player;mask=g.mask()
                assert mask[move]
                if "masks" in row:assert digest(mask)==row["masks"][index] and actor==row["actors"][index]
                obs=g.observation_v8()
                if any(int.from_bytes(obs[i:i+2],"little")==code for i in range(32,104,8)):seen("owner_holds_city")
                for cell in range(10):
                    board=104+12*cell
                    if int.from_bytes(obs[board:board+2],"little")!=code:continue
                    start=3060+8*cell
                    phase=int.from_bytes(obs[start+2:start+4],"little")-1
                    assert phase in (0,1,2),(seed,index,cell,phase)
                    owner=cell<5;role="own" if owner else "opp"
                    seen(f"{role}_stage{phase}_slot_decisions")
                    if owner and mask[0] and mask[40+cell]:
                        seen(f"stage{phase}_engage_possible")
                        if move==40+cell:seen(f"stage{phase}_engage_chosen")
                    if owner and move==0:
                        seen(f"stage{phase}_pass_chosen")
                        if phase==2:
                            if len(examples)<6:examples.append(dict(seed=seed,index=index,own=row["own"],opp=row["opp"],actor=actor,slot=cell))
                r,end,cut=g.step(move)
                if index+1==len(row["actions"]):
                    assert (end or cut) and bool(cut)==row["truncated"]
                    assert (.5 if r==0 else float((r>0)==(actor==0)))==row["score"]
                else:assert not (end or cut)
        runs[name]=dict(games=len(games),commands=decision_count,counts=counts,affected_games={k:len(v) for k,v in opportunities.items()},examples=examples,source=path.name,source_sha=sha(path))
        print(name,decision_count,counts.get("stage2_pass_chosen",0),flush=True)
    atomic_json(RAW/"babelon-observability.json",dict(binding=sha(core.__file__),runs=runs,scope="Per physical public City slot at each decision, previous observed activations are stage 0/1/2. Each end-turn denotes the elected command with this City still present. Another earlier trigger can end play; this prevalence is a count of opportunities, not guaranteed marginal damage. Both players may independently bring their one-copy Nightmare deck. No ladder-population weights."))


if __name__=="__main__":run()
