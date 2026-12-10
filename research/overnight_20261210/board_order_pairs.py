"""Resolve visible permutations of competing Last Words when only one hand slot is free."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from evaluate import load_weights,observation_width
from model import card_features
from runtime import core_root,load_engine,sha
from train import atomic_json

REPORTER=10702110
WIPE=10603210
DRAW=10604110
GENERATORS=[(7,10471130,90072110),(1,10812110,90011110)]
FILLER=10002120
EXPENSIVE=[10104120]*3+[10804110]*3+[10904110]*2


def initial(core, fixture, cards, cls, hand, units, draw):
    counts=Counter(hand+units+[draw])
    deck=[draw]
    for cid in fixture:
        if counts[cid]<3 and cards[cid]["tribe_name"]!="侵蚀者" and sum(counts.values())<40:
            deck.append(cid);counts[cid]+=1
    assert sum(counts.values())==40 and max(counts.values())<=3
    core.Game(hand+units+deck,cls,fixture,cls,18927)
    return deck


def one(core,fixtures,cards,cls,generator,token,trial,which):
    # Same cards, seat, deck, draw, turn, and cosmetic damage variation in both worlds.
    rng=np.random.default_rng(37001+173*trial+cls)
    n=2+trial%3
    slots=sorted(rng.choice(n,size=2,replace=False).tolist())
    order=[FILLER]*n
    a,b=slots
    order[a],order[b]=(REPORTER,generator) if which else (generator,REPORTER)
    hand=EXPENSIVE.copy();rng.shuffle(hand);hand.insert(int(rng.integers(9)),WIPE)
    fixture=next(d["card_ids"] for d in fixtures if d["class_id"]==cls)
    deck=initial(core,fixture,cards,cls,hand,order,DRAW)
    opponent=next(d for d in fixtures if d["class_id"]==4)
    board=[dict(card=k,atk=cards[k]["attack"],hp=(1+trial%2 if k!=FILLER else 5+trial%5),can_attack=False) for k in order]
    spec=dict(seed=170017+trial,turn=13+2*(trial%4),
              me=dict(class_id=cls,pp=10,max_pp=10,hand=hand,deck=deck,board=board,hp=9+trial%12),
              opp=dict(class_id=4,pp=9,max_pp=9,deck=opponent["card_ids"],hp=11+trial%10))
    g=core.scenario(json.dumps(spec));g.set_pov_recording(True)
    obs=g.observation_v6(); mask=g.mask()
    g.step(1+hand.index(WIPE))
    g.step(0)
    info=json.loads(g.player_information(0))
    actual=[h["card"] for h in info["self"]["hand"]]
    assert len(actual)==9
    extra=list((Counter(actual)-Counter(EXPENSIVE)).elements())
    assert len(extra)==1 and token not in deck
    target=int(extra[0] in deck)
    assert target==int(which) and (extra[0]==token)==(not which), (cls,trial,which,extra)
    return np.frombuffer(obs,np.uint8),np.frombuffer(mask,np.uint8),dict(trial=trial,owner_class=cls,slots=slots,
                left_card=order[a],right_card=order[b],draw_retained=target,generated_retained=1-target,
                true_final_hand=actual,legal=sum(mask))


def generate(out,suite,trials):
    core=load_engine();bundle=json.loads((core_root()/"data/bundle.json").read_bytes());cards={c["card_id"]:c for c in bundle["cards"]}
    ds=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
    features=[];masks=[];records=[]
    for trial in range(trials):
        for cls,generator,token in GENERATORS:
            pair=[one(core,ds,cards,cls,generator,token,trial,order) for order in (False,True)]
            assert np.array_equal(pair[0][1],pair[1][1]) and not np.array_equal(pair[0][0],pair[1][0])
            # In these fixtures the only input differences are displayed board slots.
            delta=np.flatnonzero(pair[0][0]!=pair[1][0])
            assert all(104<=x<224 or 1152+9*12<=x<1380 for x in delta), delta
            for x,m,record in pair:
                features.append(x);masks.append(m);records.append(record)
    np.savez_compressed(suite,obs=np.stack(features),mask=np.stack(masks),labels=np.array([r["draw_retained"] for r in records]),
                        groups=np.array([r["trial"] for r in records]))
    atomic_json(out,dict(layout="v6",data_sha=sha(suite),trials=trials,pairs=len(records)//2,
                         task="Given cast of Black Dimension and end turn, predict whether the Reporter's drawn card takes the final hand slot.",
                         scope="Two classes, construction-checked lists, identical imported roots up to the public board order. All labels use resolved rules.",
                         cards={str(k):cards[k]["name"] for k in [REPORTER,WIPE,DRAW,*[x for _,g,t in GENERATORS for x in (g,t)]]},cases=records))


def score(data,weights,out):
    ds=np.load(data);torch.set_num_threads(2)
    printed=card_features(json.loads((core_root()/"data/bundle.json").read_bytes()))
    results=[]
    for checkpoint in weights:
        model,update=load_weights(checkpoint,printed,"cpu");width=observation_width(model)
        dl=[];dv=[]
        for start in range(0,len(ds["labels"]),32):
            x=torch.from_numpy(ds["obs"][start:start+32,:width].copy())
            mask=torch.from_numpy(ds["mask"][start:start+32].astype(bool))
            with torch.inference_mode():logits,v=model(x)
            dl.extend(((logits[0::2]-logits[1::2]).abs()*mask[0::2]).amax(-1).tolist())
            dv.extend((v[0::2]-v[1::2]).abs().tolist())
        results.append(dict(checkpoint=str(checkpoint),sha=sha(checkpoint),update=update,pairs=len(dl),
                            max_legal_logit_delta=max(dl),max_value_delta=max(dv),avg_legal_logit_delta=float(np.mean(dl))))
    atomic_json(out,dict(dataset_sha=sha(data),models=results))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--trials",type=int,default=90)
    p.add_argument("--checkpoint",action="append",type=Path)
    a=p.parse_args()
    if a.checkpoint:score(a.data,a.checkpoint,a.out)
    else:generate(a.out,a.data,a.trials)
