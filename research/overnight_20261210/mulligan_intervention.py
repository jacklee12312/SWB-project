"""Intervene only on the acting player's opening mulligan; replay every legal subset to a true terminal."""
import argparse
import json
from pathlib import Path

import numpy as np

from natural_tactics import normal
from runtime import load_engine,core_root,sha
from scripted import board_move


def offered(core,g):
    legal=g.legal_actions()
    options={int(json.loads(core.describe_action(g,a))["option"]["option_id"].split(":")[1]):a for a in legal}
    assert list(sorted(options))==list(range(len(options))) and all(a==45+k for k,a in options.items())
    return options


def run(out,repeats,first,last):
    core=load_engine();root=core_root();decks=json.loads((root/"data/decks/fixtures.json").read_bytes())
    records=[];decisions=0;expected=0
    for roll in range(first,last):
        for own in range(7):
            for opp in range(7):
                seed=76143839+roll*11171+own*811+opp*17
                for seat in (0,1):
                    pair=(own,opp) if seat==0 else (opp,own)
                    g=normal(core,decks,*pair,seed);first_to_pick=g.decision_player==seat
                    # Separate future tie-break streams per player. An earlier opponent mulligan consumes
                    # one decision from its stream in each counterfactual and is held fixed.
                    if not first_to_pick:
                        ob=np.frombuffer(g.observation_v6(),np.uint8)
                        assert ob[978]&1
                        fixed=np.random.default_rng(np.random.SeedSequence([seed,1-seat,7201]))
                        g.step(board_move(ob,g.legal_actions(),fixed))
                    assert g.decision_player==seat and g.observation_v6()[978]&1
                    view=np.frombuffer(g.observation_v6(),np.uint8).copy();moves=offered(core,g)
                    private=json.loads(g.player_information(seat));assert private["opponent"]["hand"]==[]
                    hand=[c["card"] for c in private["self"]["hand"]];assert len(moves)==2**len(hand)
                    ys=[];lengths=[];post=[];outcomes=[]
                    for k in range(len(moves)):
                        e=g.clone_game();assert e.mask()[moves[k]];e.step(moves[k])
                        next_view=json.loads(e.player_information(seat))
                        # mulligan_draw is privately disclosed even if a first-turn draw followed the replacement.
                        after=hand.copy()
                        replacements=[r for r in next_view["observed_events"] if r["kind"]=="mulligan_draw" and r["owner"]==0]
                        assert len(replacements)==k.bit_count()
                        for row in replacements:after[int(row["amount"])]=row["card"]
                        post.append(after)
                        randoms=[np.random.default_rng(np.random.SeedSequence([seed,j,98473])) for j in (0,1)]
                        for step in range(1,2001):
                            actor=e.decision_player;legal=e.legal_actions()
                            z=np.frombuffer(e.observation_v6(),np.uint8)
                            a=board_move(z,legal,randoms[actor]);reward,done,cut=e.step(a)
                            if done or cut:
                                score=.5 if reward==0 else float((reward>0)==(actor==seat))
                                if e.winner is not None and e.winner in (0,1):assert score==float(e.winner==seat)
                                ys.append(score);lengths.append(step+1);outcomes.append(int(bool(cut)));break
                        else:raise RuntimeError("Game did not terminate")
                    decisions+=sum(lengths)
                    records.append(dict(roll=roll,own=own,opponent=opp,seat=seat,seed=seed,first=int(first_to_pick),
                        obs=view,hand=hand,post=post,score=ys,commands=lengths,truncated=outcomes))
                expected+=2
        print("completed repeat",roll,"openings",len(records),"native decisions",decisions,flush=True)
    assert expected==len(records)==(last-first)*98
    np.savez_compressed(out,**{k:np.stack([r[k] for r in records]) for k in records[0]},repeats=repeats,first_roll=first,last_roll=last,
        decisions=decisions,binding=sha(root/"python/swb_core.pyd"),board_source=sha(Path(__file__).with_name("scripted.py")),
        deck_sha=sha(root/"data/decks/fixtures.json"))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True)
    p.add_argument("--repeats",type=int,default=16);p.add_argument("--first",type=int,default=0);p.add_argument("--last",type=int,default=16)
    a=p.parse_args();assert 0<=a.first<a.last<=a.repeats;run(a.out,a.repeats,a.first,a.last)
