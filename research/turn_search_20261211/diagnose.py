"""Replay held-out natural roots and compare the frozen actor's command at each planned boundary."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
import torch
from experiment import Player,opening,make_row,save_json
from runtime import load_engine,core_root
from turn_search import observe,legal,generate,fallback,signature
ROOT=Path(__file__).resolve().parent
def run():
    bank=json.loads((ROOT/"raw/natural-exact-800.json").read_bytes())
    core=load_engine();decks=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
    model=Player(ROOT/"raw/parent.pt","cpu",False);torch.set_num_threads(2)
    def greedy(rows):
        with torch.inference_mode():return model.distributions(rows)[0].logits.argmax(1).tolist()
    gs=[];plans=[];ref=[];planned=[];flags=Counter()
    for r in bank["rows"]:
        g=opening(core,decks,r["a"],r["b"],r["seed"])
        for a in r["prefix"]:g.step(a)
        o=observe(g);acts=legal(g);pp=generate(core,g,o,acts,flags)
        gs.append(g);plans.append(pp)
        ref.append(make_row(o,fallback(acts,"action")));planned.append(make_row(o,pp))
    base_idx=greedy(ref);chosen=greedy(planned);records=[]
    for i,(g,pp) in enumerate(zip(gs,plans)):
        o=observe(g);acts=legal(g)
        ordinary=int(ref[i].first[base_idx[i]])
        p=pp[chosen[i]];actual=[];seat=g.decision_player;t=g.turn
        record=dict(seed=bank["rows"][i]["seed"],turn=t,phase=bank["rows"][i]["phase"],legal=len(acts),
                    actor=ordinary,planned=list(p.actions),actor_offered=ordinary in planned[i].first,
                    reason=p.reason,committed=actual)
        before=o;maximum=len(p.actions)
        for j,act in enumerate(p.actions):
            if g.terminated or g.truncated or g.turn!=t or g.decision_player!=seat:break
            o=observe(g);moves=legal(g)
            if j and signature(o,moves,before)!=p.expected[j-1]:break
            r=make_row(o,fallback(moves,"action"));idx=greedy([r])[0];actor=int(r.first[idx])
            actual.append(dict(action=act,actor=actor,pp=int(o[6]),options=len(moves)))
            before=o;g.step(act)
        records.append(record)
    stats=Counter()
    for r in records:
        stats.update(roots=1,actor_excluded=int(not r["actor_offered"]),first_diff=int(r["actor"]!=r["planned"][0]))
        for j,c in enumerate(r["committed"]):
            if c["action"]==0:
                stats.update(ended=1,actor_would_continue=int(c["actor"]!=0),
                             suffix_end_against_actor=int(j>0 and c["actor"]!=0),pp_left_against_actor=c["pp"]*int(c["actor"]!=0))
    save_json(ROOT/"raw/natural-plan-diagnosis.json",dict(stats=dict(stats),records=records))
    print(stats)

if __name__=="__main__":run()

