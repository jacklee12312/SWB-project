"""Matched hidden-archetype games. Only recipient-projected data enters feature construction."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from runtime import core_root,load_engine,sha
from scripted import board_move


def public_features(audit,signature_ids):
    """All arguments can be reconstructed by the observer, including the fixed candidate deck vocabulary."""
    opponent=audit["opponent"]
    assert opponent["hand"]==[]
    index={cid:i for i,cid in enumerate(signature_ids)}
    def counts(ids):
        result=np.zeros(len(index),np.uint8)
        for cid,n in Counter(ids).items():
            if cid in index:result[index[cid]]=min(255,n)
        return result
    events=audit["observed_events"]
    events=[r for r in events if r["owner"]==1 and r["kind"]=="card_played"]
    board=counts(r["card"] for r in opponent["board"])
    known=counts(audit["known_enemy_hand"])
    grave=counts(opponent["graveyard"])
    all_plays=counts(e["card"] for e in events)
    public_nums=np.array([opponent["hp"],opponent["pp"],opponent["max_pp"],opponent["hand_count"],opponent["deck_count"],
                          len(opponent["board"]),opponent["shadows"],len(events),audit["self"]["hp"]],dtype=np.float32)
    return board,known,grave,all_plays,public_nums


def labels_after_capture(game,observer,signature_ids):
    # Privileged outcomes kept strictly in separate fields; never sent to actor or public_features.
    opponent=json.loads(game.player_information(1-observer))["self"]
    hand={r["card"] for r in opponent["hand"]}
    return np.asarray([cid in hand for cid in signature_ids],np.uint8)


def capture(game,observer,stage,ids,roll,deck,seat,group,policy):
    public=json.loads(game.player_information(observer))
    packed=bytes(game.observation_v6(observer))
    board,known,grave,played,nums=public_features(public,ids)
    label=labels_after_capture(game,observer,ids)
    assert np.all(label[known>0])
    return dict(obs=np.frombuffer(packed,np.uint8).copy(),board=board,known=known,grave=grave,played=played,nums=nums,hand=label,
                stage=stage,roll=roll,group=group,deck=deck,seat=seat,behavior=policy)


def run(policy,out,trials):
    core=load_engine();root=core_root()
    deck_path=root/"data/decks/fixtures.json";ds=json.loads(deck_path.read_bytes())
    a,b=set(ds[3]["card_ids"]),set(ds[4]["card_ids"])
    assert ds[3]["class_id"]==ds[4]["class_id"] and len(a&b)==8 and len(a^b)==15
    sig=sorted(a^b)
    ids=np.array(sig);examples=[];groups=[]
    tag=0 if policy=="uniform" else 1
    for roll in range(trials):
        for own in range(len(ds)):
            for seat in (0,1):
                group=(roll*len(ds)+own)*2+seat
                seed=84000001+group*97
                initial=[]
                for kind,j in enumerate((3,4)):
                    sides=(own,j) if seat==0 else (j,own)
                    d,e=ds[sides[0]],ds[sides[1]]
                    g=core.Game(d["card_ids"],d["class_id"],e["card_ids"],e["class_id"],seed);g.set_pov_recording(True);g.reset(seed)
                    start=capture(g,seat,0,sig,roll,kind,seat,group,tag);examples.append(start)
                    audit=json.loads(g.player_information(seat))
                    initial.append((g.observation_v6(seat),audit))
                    # Common behavior chance between the two worlds for the same seat and public schedule.
                    rng=np.random.default_rng(seed+121767);recorded={0}
                    for _ in range(500):
                        actor=g.decision_player
                        ob=np.frombuffer(g.observation_v6(),np.uint8);legal=g.legal_actions()
                        if actor==seat:
                            stage=int(ob[22])
                            if stage>=5:break
                            if 1<=stage<=4 and stage not in recorded and len(legal)>1:
                                audit=json.loads(g.player_information(seat))
                                if audit["active_player"]==seat and audit["pending"] is None:
                                    sample=capture(g,seat,stage,sig,roll,kind,seat,group,tag)
                                    assert sample["nums"][3]==ob[16]
                                    examples.append(sample);recorded.add(stage)
                                    if stage==4:break
                        action=int(rng.choice(legal)) if policy=="uniform" else board_move(ob,legal,rng)
                        _,done,truncated=g.step(action)
                        if done or truncated:break
                    groups.append([group,kind,len(recorded)])
                assert initial[0]==initial[1],(group,"opening disclosure depends on secret archetype")
    data={k:np.stack([row[k] for row in examples]) for k in examples[0]}
    np.savez_compressed(out,**data,signature_ids=ids,exclusive_to=np.asarray([int(i in b) for i in sig]),
        initial_pair_count=len(groups)//2,groups=np.array(groups),bundle_sha=sha(root/"data/bundle.json"),
        decks_sha=sha(deck_path),binding_sha=sha(root/"python/swb_core.pyd"),probability_prior=.5)
    print(json.dumps(dict(policy=policy,games=len(groups),matched_openings=len(groups)//2,rows=len(examples),
                          stage_counts={int(k):v for k,v in Counter(int(row["stage"]) for row in examples).items()})))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--policy",choices=["uniform","board"],required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--trials",type=int,default=40)
    a=p.parse_args();run(a.policy,a.out,a.trials)
