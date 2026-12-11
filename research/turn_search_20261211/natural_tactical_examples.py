"""Recreate real loss-to-win transitions and verify every command against the stored trajectory digest."""
import json
from pathlib import Path
import torch

from experiment import Player,collect,save_json
from runtime import core_root, load_engine
from summarize import score

ROOT=Path(__file__).resolve().parent
RAW=ROOT/"raw"

def run():
    torch.set_num_threads(1)
    core=load_engine();decks=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
    models={}
    for seed in (1901,2501):
        cp=next(p for p in RAW.glob(f"swb-research-*/results/s{seed}-action/weights-0012.pt")
                if json.loads((p.parents[2]/"contract.json").read_bytes())["mode"]=="paired_replica")
        models[seed]=Player(cp,"cpu",False)
    summary=[]
    cfg=dict(width=3,depth=6,cap=40,keep=7,worlds=2)
    for main,rival in ((1901,2501),(2501,1901)):
        files=[RAW/f"independent-tactical/s{main}-cross-{label}/arena.json" for label in ("plain","tactical")]
        rows=[{(r["a"],r["b"],r["seed"],r["seat"]):r for r in json.loads(p.read_bytes())["records"]} for p in files]
        for key,base in rows[0].items():
            better=rows[1][key]
            if score(base)!=0 or score(better)!=1:continue
            traces=[];matches=[]
            for mode,truth in (("action",base),("certificate",better)):
                events=[]
                def note(_,g,a):
                    spec=json.loads(core.live_view(g,g.decision_player,0,include_redraw_counts=True))
                    desc=json.loads(core.describe_action(g,a))
                    events.append(dict(turn=g.turn,seat=g.decision_player,action=a,description=desc,
                        own_hp=spec["me"]["hp"],rival_hp=spec["opp"]["hp"],pp=spec["me"]["pp"],
                        own_board=spec["me"]["board"],rival_board=spec["opp"]["board"]))
                _,games,_,_=collect([models[main],models[rival]],[mode,"action"],[key],decks,False,0,cfg,False,command_observer=note)
                matches.append(games[0]["trace"]==truth["trace"] and games[0]["opening"]==truth["opening"] and games[0]["winner"]==truth["winner"])
                traces.append(events)
            diff=next((i for i,(x,y) in enumerate(zip(*traces)) if x["action"]!=y["action"]),None)
            entry=dict(model_seed=main,opponent_seed=rival,deal=key,verified=matches,differ_at=diff)
            if diff is not None:
                entry["pivot"]=[e for e in traces[0][diff:diff+1]]
                for path,label in zip(traces,("plain","tactical")):
                    at=path[diff]
                    entry[label]=[dict(action=e["action"],description=e["description"],rival_hp=e["rival_hp"],pp=e["pp"])
                                  for e in path[diff:] if e["turn"]==at["turn"] and e["seat"]==at["seat"]]
                    entry[label+"_turns"]=path[-1]["turn"]
            summary.append(entry)
    save_json(RAW/"natural-tactical-examples.json",dict(cases=summary,verified=sum(all(x["verified"]) for x in summary)))
    print("fully reproduced",sum(all(x["verified"]) for x in summary),"of",len(summary))
if __name__=="__main__":run()

