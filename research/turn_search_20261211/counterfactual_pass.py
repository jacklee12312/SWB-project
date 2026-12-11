"""Paired continuation rollouts after a disputed end turn on fixed, naturally reached states."""
import json
from pathlib import Path
import numpy as np
import torch
from experiment import Player,opening,save_json
from runtime import core_root,load_engine
from turn_search import legal,observe
ROOT=Path(__file__).resolve().parent
RAW=ROOT/"raw"
def run():
    torch.set_num_threads(2)
    parent=Player(RAW/"parent.pt","cpu",False)
    core=load_engine();decks=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
    source={(r["seed"],r["turn"]):r for r in json.loads((RAW/"natural-exact-800.json").read_bytes())["rows"]}
    measured=json.loads((RAW/"natural-plan-diagnosis.json").read_bytes())["records"]
    states=[];metadata=[];streams=[]
    for r in measured:
        for decision,c in enumerate(r["committed"]):
            if c["action"]!=0 or c["actor"]==0:continue
            q=source[r["seed"],r["turn"]];g=opening(core,decks,q["a"],q["b"],q["seed"])
            for a in q["prefix"]+[x["action"] for x in r["committed"][:decision]]:g.step(a)
            p=g.decision_player
            assert 0 in legal(g) and c["actor"] in legal(g)
            for repeat in range(8):
                for treatment,act in (("end",0),("continue",c["actor"])):
                    world=g.clone_game();world.step(act)
                    states.append(world)
                    metadata.append(dict(seed=r["seed"],turn=r["turn"],player=p,rep=repeat,arm=treatment,first=act,commands=1))
                    streams.append([np.random.default_rng(np.random.SeedSequence([r["seed"],r["turn"],repeat,seat,784131])) for seat in (0,1)])
    for _ in range(400):
        active=[i for i,g in enumerate(states) if not (g.terminated or g.truncated)]
        if not active:break
        for s in range(0,len(active),64):
            batch=active[s:s+64]
            obs=np.stack([observe(states[i]) for i in batch])
            masks=np.stack([np.frombuffer(states[i].mask(),np.uint8) for i in batch])
            with torch.inference_mode():
                logits,_=parent.net(torch.from_numpy(obs))
                probs=logits.masked_fill(~torch.from_numpy(masks).bool(),-1e9).softmax(1).numpy()
            for i,pr in zip(batch,probs):
                g=states[i];p=g.decision_player;pr=pr.astype(np.float64)
                a=int(streams[i][p].choice(112,p=pr/pr.sum()))
                g.step(a);metadata[i]["commands"]+=1
    for g,r in zip(states,metadata):
        r["score"]=float(g.winner==r["player"]) if g.terminated and g.winner in (0,1) else .5
        r["censored"]=not g.terminated
    summary={k:float(np.mean([r["score"] for r in metadata if r["arm"]==k])) for k in ("end","continue")}
    save_json(RAW/"counterfactual-passes.json",dict(records=metadata,score=summary,censored=sum(r["censored"] for r in metadata),
              scope="Selected disputed passes only. Same physical state, fixed initial intervention and paired independent per-seat action streams. Frozen parent samples all subsequent moves from its legal observation; 400-command followup cap."))
    print(summary,len(metadata))
if __name__=="__main__":run()

