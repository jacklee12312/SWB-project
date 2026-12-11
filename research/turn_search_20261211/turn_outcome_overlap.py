"""Compare the actual end states of different action orders from the same natural roots."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from runtime import core_root,load_engine
from state_turn_intervention import ROOT,RAW,roots_for
from experiment import Player,save_json
from turn_search import legal,observe

def digest(value):
    if not isinstance(value,bytes):value=value.encode()
    return hashlib.sha256(value).hexdigest()

def capture(core,root,path):
    g=root.clone_game()
    for a in path:
        if g.terminated or g.truncated or a not in legal(g):raise ValueError("Replayed turn command is no longer legal")
        g.step(a)
    views=[core.live_view(g,seat,0,include_redraw_counts=True) for seat in (0,1)]
    spec=json.loads(views[0])
    keys=("hp","max_hp","pp","max_pp","evo","super_evo","extra_pp_available","extra_pp_uses","board","deck_count","shadows")
    material=[{k:spec[side].get(k) for k in keys}|{"hand_count":len(spec[side]["hand"])+spec[side]["hand_hidden"]} for side in ("me","opp")]
    status=(g.turn,g.decision_player,g.terminated,g.truncated,g.winner)
    o=observe(g).copy();mask=np.frombuffer(g.mask(),np.uint8).copy()
    hashes=dict(engine=digest(g.fingerprint()),povs=digest(observe(g,0).tobytes()+observe(g,1).tobytes()+g.mask()),
                next_observation=digest(o.tobytes()+g.mask()),
                projections=digest(json.dumps([status,views],separators=(",",":"))),
                board_and_resources=digest(json.dumps([status,material],sort_keys=True,separators=(",",":"))))
    return hashes,None if g.terminated or g.truncated else (o,mask)

def run():
    core=load_engine();decks=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
    study=json.loads((RAW/"state-turn-intervention.json").read_bytes())
    if not study["complete"]:raise ValueError("Incomplete state-turn intervention")
    counts={arm:Counter() for arm in ("B_actor","B_search")}
    torch.set_num_threads(1);parent=Player(RAW/"parent.pt","cpu",False)
    logits_check={arm:[] for arm in counts}
    for i in range(49):
        roots={meta["turn"]:(meta,g) for meta,g in roots_for(core,decks,i)}
        cache={}
        for r in (r for r in study["rows"] if r["game"]==i):
            meta,g=roots[r["turn"]]
            if meta["observation_hash"]!=r["observation_hash"]:raise ValueError("Different original player view")
            result={}
            for arm in ("A","B_actor","B_search"):
                key=(r["turn"],tuple(r[arm]["path"]))
                if key not in cache:cache[key]=capture(core,g,key[1])
                result[arm]=cache[key]
            for arm,c in counts.items():
                c["total"]+=1
                if r[arm]["path"]==r["A"]["path"]:continue
                c["changed_order"]+=1
                hashes_a,tail_a=result["A"];hashes_b,tail_b=result[arm]
                for field in hashes_a:c[field]+=hashes_a[field]==hashes_b[field]
                if hashes_a["engine"]==hashes_b["engine"] and tail_a is not None and tail_b is not None:
                    obs=np.stack([tail_a[0],tail_b[0]]);masks=np.stack([tail_a[1],tail_b[1]])
                    with torch.inference_mode():
                        logits,_=parent.net(torch.from_numpy(obs))
                        probs=logits.masked_fill(~torch.from_numpy(masks).bool(),-1e9).softmax(1).numpy()
                    logits_check[arm].append(dict(game=i,turn=r["turn"],model_seed=r["model_seed"],
                                                  max_probability_change=float(abs(probs[0]-probs[1]).max()),
                                                  changed_greedy=bool(probs[0].argmax()!=probs[1].argmax())))
    save_json(RAW/"turn-outcome-overlap.json",dict(results=counts,policy_checks=logits_check,source="state-turn-intervention.json",
        scope="Only the different sequences chosen by two models. Board/resource equality is a reporting description, not a transposition-table key."))
    print({k:dict(v) for k,v in counts.items()})

if __name__=="__main__":run()

