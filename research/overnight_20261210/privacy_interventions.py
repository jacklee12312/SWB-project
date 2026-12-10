"""Paired hidden-world interventions at imported decision boundaries. No hidden field enters either policy."""
from collections import Counter
from copy import deepcopy
import argparse
import hashlib
import json
import random
from pathlib import Path
from runtime import core_root,load_engine
from train import atomic_json

def run(out,trials,version=None):
    core=load_engine()
    decks=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
    checks=Counter();failures=[];digest=hashlib.sha256()
    for trial in range(trials):
        for i,left in enumerate(decks):
            for j,right in enumerate(decks):
                rng=random.Random(370001+trial*251+i*7+j)
                sizes=(9,3,6,1)
                spec={"seed":381,"turn":15}
                for label,d,offset in [("me",left,0),("opp",right,1)]:
                    choices=d["card_ids"];n=sizes[(trial+offset)%4]
                    pile_len=(40,41,57,3)[(trial+i+offset)%4]
                    deck=rng.choices(choices,k=pile_len)
                    hand=rng.choices(choices,k=n)
                    spec[label]={"class_id":d["class_id"],"pp":8,"max_pp":8,"turns_started":7,
                                 "hand":hand,
                                 "deck":deck,"board":[{"card":10001110,"atk":2,"hp":3}]}
                for viewer in (0,1):
                    hidden_label=("opp","me")[viewer]
                    hidden_cards=(right,left)[viewer]["card_ids"]
                    alt=deepcopy(spec)
                    # Keep a control slot for multi-card hands, and resample all other private positions.
                    h=alt[hidden_label]["hand"]
                    for k in range(len(h)):
                        if len(h)>=3 and k==0:continue
                        h[k]=rng.choice([cid for cid in hidden_cards if cid!=h[k]])
                    rng.shuffle(alt[hidden_label]["deck"])
                    own_label=("me","opp")[viewer]
                    rng.shuffle(alt[own_label]["deck"])
                    worlds=[]
                    for s in (spec,alt):
                        g=core.scenario(json.dumps(s));g.set_pov_recording(True);worlds.append(g)
                    a,b=worlds
                    selected=version or (5 if hasattr(a,"observation_v5") else 4)
                    encoded=lambda g,seat:getattr(g,f"observation_v{selected}")(seat)
                    xa,xb=encoded(a,viewer),encoded(b,viewer)
                    ia,ib=[json.loads(g.player_information(viewer)) for g in worlds]
                    positive=encoded(a,1-viewer)!=encoded(b,1-viewer)
                    same_actor_mask=viewer!=a.decision_player or a.mask()==b.mask()
                    checks["hidden_pairs"]+=1
                    checks["equal_actor_input"]+=int(xa==xb)
                    checks["equal_full_disclosure"]+=int(ia==ib)
                    checks["equal_active_mask_or_nonacting"]+=int(same_actor_mask)
                    checks["owner_positive_control_changed"]+=int(positive)
                    digest.update(xa);digest.update(xb)
                    if xa!=xb or ia!=ib or not same_actor_mask or not positive:
                        if len(failures)<8:
                            failures.append(dict(i=i,j=j,trial=trial,viewer=viewer,unequal_input=[i for i,(x,y) in enumerate(zip(xa,xb)) if x!=y],
                                       different_audit_fields=[k for k in ia if ia[k]!=ib[k]],owner_changed=positive,active_mask=same_actor_mask))
    atomic_json(out,dict(trials=trials,counts=dict(checks),examples=failures,sha256=digest.hexdigest(),
                         scope="Static imported positions, seed-fixed, both observer roles; alter unknown opponent hand identities and shuffle both decks. Separate owner-visible positive control."))
    if failures:raise SystemExit(2)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--trials",type=int,default=12)
    p.add_argument("--observation-version",type=int,choices=(4,5,6,7,8,9))
    a=p.parse_args();run(a.out,a.trials,a.observation_version)
