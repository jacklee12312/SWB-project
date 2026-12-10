"""Sample one actionable turn per player, with public covariates separated from private regression targets."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from natural_tactics import normal
from runtime import core_root,load_engine,sha
from scripted import board_move


class Vocabulary:
    def __init__(self,decks):
        self.ids=sorted(set(c for d in decks for c in d["card_ids"]))
        self.index={v:i for i,v in enumerate(self.ids)}
        self.other=len(self.ids)

    def counts(self,values):
        row=np.zeros(self.other+1,np.int16)
        for card in values:
            if card is not None:row[self.index.get(card,self.other)]+=1
        return row


def public_record(audit,vocab):
    own,opp=audit["self"],audit["opponent"]
    assert not opp["hand"]
    ev=audit["observed_events"]
    def plays(events):
        return vocab.counts(e["card"] for e in events if e["owner"]==1 and e["kind"]=="card_played")
    known=vocab.counts(audit["known_enemy_hand"])
    return dict(classes=[own["class"],opp["class"]],numbers=[own["hp"],opp["hp"],opp["hand_count"],opp["deck_count"],
        own["turns_started"],opp["turns_started"],opp["pp"],opp["max_pp"],int(known.sum())],
        board=vocab.counts(c["card"] for c in opp["board"]),grave=vocab.counts(opp["graveyard"]),
        known=known,recent=plays(ev[-24:]),plays=plays(ev))


def capture(game,seat,public,vocab):
    row=public_record(public,vocab)
    # Privileged hand is read only for the loss and soundness check after features are sealed.
    actual=Counter(c["card"] for c in json.loads(game.player_information(1-seat))["self"]["hand"])
    known=Counter(public["known_enemy_hand"])
    assert not known-actual and sum(actual.values())==public["opponent"]["hand_count"]
    row["label"]=vocab.counts((actual-known).elements())
    assert row["label"].sum()+row["known"].sum()==sum(actual.values())
    return row


def collect(out,behavior,repeats,bank_path,public_recorder=None):
    root=core_root();core=load_engine();decks=json.loads((root/"data/decks/fixtures.json").read_bytes())
    vocab=Vocabulary(decks);records=[];games=0;decisions=0
    if bank_path:
        with np.load(bank_path) as data:
            actions=data["actions"];repeats=int(data["trials"]);trace_seed=int(data["seed"])
    for col,(i,j) in enumerate((i,j) for i in range(7) for j in range(7)):
        trace_offset=0
        for roll in range(repeats):
            seed=trace_seed*100003+col+roll*49 if bank_path else 182490313+roll*10513+col*103
            rng=np.random.default_rng(seed+773);game=normal(core,decks,i,j,seed);last=[-1,-1]
            for step in range(2000):
                if game.terminated:break
                actor=game.decision_player;obs=np.frombuffer(game.observation_v6(),np.uint8)
                legal=game.legal_actions();turn=int(obs[21])
                if turn>last[actor] and len(legal)>1:
                    pub=json.loads(game.player_information(actor))
                    if pub["active_player"]==actor and pub["pending"] is None and pub["self"]["turns_started"]>0:
                        assert turn==pub["self"]["turns_started"]
                        if public_recorder is not None:public_recorder(pub)
                        row=capture(game,actor,pub,vocab);row.update(roll=roll,match=col,seat=actor,seed=seed)
                        records.append(row);last[actor]=turn
                if bank_path:
                    a=int(actions[trace_offset,col]);trace_offset+=1;assert a in legal
                elif behavior=="board":a=board_move(obs,legal,rng)
                else:a=int(rng.choice(legal))
                _,done,trunc=game.step(a);decisions+=1
                if done or trunc:break
            else:raise RuntimeError((seed,"decision cap"))
            games+=1
    assert records and games==49*repeats
    if out is None:return records
    np.savez_compressed(out,**{k:np.stack([r[k] for r in records]) for k in records[0]},vocab=vocab.ids,
        agent=behavior,trace_sha=sha(bank_path) if bank_path else "",binding=sha(root/"python/swb_core.pyd"),
        games=games,decisions=decisions,repeats=repeats)
    print(games,decisions,len(records),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True)
    p.add_argument("--behavior",choices=["uniform","board","small4m"],required=True);p.add_argument("--repeats",type=int,default=20)
    p.add_argument("--trace",type=Path)
    a=p.parse_args();collect(a.out,a.behavior,a.repeats,a.trace)
