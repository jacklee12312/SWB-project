"""Verify a repeatable legal menu loop on an ordinary all-keep opening."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from experiment import opening,save_json
from runtime import core_root,load_engine
from turn_search import observe,legal
from scripted import board_move
ROOT=Path(__file__).resolve().parent
def menu(core,g):
    for a in legal(g):
        d=json.loads(core.describe_action(g,a))
        if d["type"]!="begin_fusion":continue
        c=g.clone_game();c.step(a)
        for b in legal(c):
            option=(json.loads(core.describe_action(c,b)).get("option") or {}).get("option_id")
            if option=="fusion:cancel":return a,b
    return None
def frame(g,p):
    # Offline diagnostic after the legal pair has been identified. Fingerprints
    # and hidden state are never passed to the policy or proposal generator.
    truth=json.loads(g.fingerprint())
    def digest(data):return hashlib.sha256(data).hexdigest()
    return dict(view=digest(g.observation_v4(p)),mask=digest(g.mask()),turn=g.turn,
                players=digest(json.dumps(truth["state"]["players"],sort_keys=True).encode()),
                rng=digest(json.dumps(truth["rng_state"],sort_keys=True).encode()))
def run():
    core=load_engine();decks=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
    cases=[]
    for i in range(49):
        a,b=divmod(i,7);seed=674201000+i;g=opening(core,decks,a,b,seed);rng=np.random.default_rng(seed);prefix=[]
        while len(prefix)<135 and not g.terminated and not g.truncated:
            pair=menu(core,g)
            if pair:
                p=g.decision_player;before=frame(g,p);after=[]
                for _ in range(32):
                    for act in pair:
                        assert act in legal(g);g.step(act)
                    after.append(frame(g,p))
                assert all(v["turn"]==before["turn"] and v["players"]==before["players"] and v["rng"]==before["rng"] and v["mask"]==before["mask"] for v in after)
                cases.append(dict(seed=seed,a=a,b=b,seat=p,prefix=prefix,loop=pair,iterations=32,
                                  identical_model_views=sum(v["view"]==before["view"] for v in after),distinct_views=len(set(v["view"] for v in after)),
                                  initial=before,last=after[-1],commands_used=64))
                break
            move=board_move(observe(g),legal(g),rng);g.step(move);prefix.append(move)
        if len(cases)>=8:break
    assert cases
    save_json(ROOT/"raw/all-keep-menu-cycles.json",dict(cases=cases,mechanism="begin_fusion then choose/fusion:cancel",
              scope="A legal witness, not proof that every capped training game followed this loop."))
    print(len(cases),sum(c["iterations"] for c in cases))
if __name__=="__main__":run()

