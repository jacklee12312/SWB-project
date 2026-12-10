"""Information revealed by an observable conditional board clear, using real fixture cards."""
from collections import Counter,defaultdict
from itertools import combinations
import argparse
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
from runtime import Matches,core_root,load_engine,sha
from train import atomic_json

GENERAL=10502120
HIGH=10544110
ZOE=10444120
TOKEN=90011110


def top(hand,by):
    return sum(sorted((by[c]["cost"] for c in hand),reverse=True)[:3])


def receipt(g,who):
    return (g.player_information(who),g.observation_v6(who),g.mask() if g.decision_player==who else b"")


def digest(key):
    return hashlib.sha256(key[0].encode()+b"\0"+key[1]+key[2]).hexdigest()


def entropy(p):
    return sum(-x*math.log2(x) for x in (p,1-p) if x)


def exact(deck,by,threshold):
    counter=Counter()
    for hand in combinations(deck,4):
        counter[(top(hand,by),HIGH in hand,ZOE in hand)]+=1
    n=sum(counter.values());assert n==math.comb(len(deck),4)
    def row(values):
        totals=sum(v for k,v in values)
        return dict(worlds=totals,probability=totals/n,high=sum(v*k[1] for k,v in values)/totals,
                    zoe=sum(v*k[2] for k,v in values)/totals)
    rows={"prior":row(list(counter.items()))}
    for yes in (False,True):
        rows["clear" if yes else "survives"]=row([(k,v) for k,v in counter.items() if (k[0]<threshold)==yes])
    rows["threshold_ties"]=sum(v for k,v in counter.items() if k[0]==threshold)
    rows["information_bits_in_signal"]=entropy(rows["clear"]["probability"])
    for key in ("high","zoe"):
        rows[key+"_mutual_information_bits"]=entropy(rows["prior"][key])-sum(rows[s]["probability"]*entropy(rows[s][key]) for s in ("clear","survives"))
    return rows


def constructed(core,deck,home,by,n):
    own=[10634120,10632110,10803310,10031310];threshold=top(own,by)
    remaining=list(home["card_ids"])
    for c in [GENERAL,*own]:remaining.remove(c)
    exact_rows=exact(deck["card_ids"],by,threshold)
    groups=defaultdict(set);hidden_keys=set();observed=Counter();examples={}
    rng=random.Random(31884091)
    for trial in range(n):
        cards=list(deck["card_ids"]);rng.shuffle(cards)
        hand=cards[:4];total=top(hand,by);strong=threshold>total
        for occupied in (False,True):
            spec=dict(seed=1223,turn=11,me=dict(class_id=3,pp=5,max_pp=5,turns_started=5,evo=2,super_evo=0,
                board=[dict(card=GENERAL,atk=by[GENERAL]["attack"],hp=by[GENERAL]["life"],can_attack=False)],hand=own,deck=remaining),
                opp=dict(class_id=4,turns_started=5,board=[dict(card=TOKEN,atk=1,hp=1)] if occupied else [],hand=hand,deck=cards[4:]))
            g=core.scenario(json.dumps(spec));g.set_pov_recording(True)
            assert g.mask()[40]
            pre=receipt(g,0);groups[("pre",occupied)].add(digest(pre))
            hidden_keys.add(digest(receipt(g,1)))
            g.step(40);post=receipt(g,0)
            info=json.loads(post[0]);after=len(info["opponent"]["board"])
            assert after==int(occupied and not strong)
            key=("post",occupied,after);groups[key].add(digest(post))
            mark=(occupied,strong)
            if mark not in examples:examples[mark]=dict(trial=trial,enemy_hand=hand,enemy_total=total,visible_before=digest(pre),visible_after=digest(post))
        observed[(strong,HIGH in hand,ZOE in hand)]+=1
    assert len(hidden_keys)>10 and all(len(x)==1 for x in groups.values()),{str(k):len(v) for k,v in groups.items()}
    assert groups[("post",True,0)]!=groups[("post",True,1)]
    assert sorted(examples)==[(False,False),(False,True),(True,False),(True,True)]
    assert examples[False,False]["visible_after"]==examples[False,True]["visible_after"]
    return dict(native_pairs=n,native_evolutions=2*n,prior="four physical cards uniformly without replacement from the fixed 40-card Dragon list; one generated Fairy or an empty opposing board",
        own_hand=own,own_threshold=threshold,exact=exact_rows,distinct_owner_views=len(hidden_keys),
        positive_and_negative_controls={str(k):v for k,v in examples.items()},sample=[dict(clear=good,high=hi,zoe=z,n=v) for (good,hi,z),v in sorted(observed.items())])


def constructed_matches(core,home,away,by,n):
    # Each actor follows a simple policy using only their current hand, board and legal mask.
    white={10403120,10644120,10741110}
    rows=[];failed=0
    for t in range(n):
        seed=31893031+t
        decks=[home,away]
        batch=Matches(0,1,1,pairs=[(0,1)],seeds=[seed],deck_definitions=decks,observation_version=6)
        g=core.Game(home["card_ids"],3,away["card_ids"],4,seed)
        g.set_pov_recording(True);g.reset(seed)
        found=False;prefix=[]
        for tick in range(60):
            actor=g.decision_player;v=g.observation_v6();legal=g.legal_actions()
            assert batch.mask[0].tobytes()==g.mask() and batch.obs[0].tobytes()==v
            info=json.loads(g.player_information(actor));hand=[c["card"] for c in info["self"]["hand"]]
            board=[c["card"] for c in info["self"]["board"]];other=info["opponent"]["board"]
            if v[1]!=1:move=45
            elif actor==0 and GENERAL in board and 40+board.index(GENERAL) in legal and other:
                move=40+board.index(GENERAL);found=True
            elif actor==0 and GENERAL not in board and GENERAL in hand and 1+hand.index(GENERAL) in legal:
                move=1+hand.index(GENERAL)
            elif actor==1 and not board:
                move=next((1+i for i,c in enumerate(hand) if c in white and 1+i in legal),0)
            else:move=0
            assert move in legal,(seed,tick,move,legal)
            if found:
                enemy_hand=[c["card"] for c in json.loads(g.player_information(1))["self"]["hand"]]
                own_total=top(hand,by);enemy_total=top(enemy_hand,by)
            _,terminal,cut=g.step(move);batch.step(np.array([move],np.int64));prefix.append(move)
            if terminal or cut:break
            if found:
                assert len(other)==1 and other[0]["card"] in white
                cleared=len(json.loads(g.player_information(0))["opponent"]["board"])==0
                assert (own_total>enemy_total)==cleared and batch.obs[0].tobytes()==g.observation_v6()
                rows.append(dict(seed=seed,when=tick,own=own_total,opponent=enemy_total,cleared=cleared,commands=prefix));break
        if not found:failed+=1
    assert len(rows)+failed==n and {r["cleared"] for r in rows}=={False,True}
    return dict(normal_resets=n,reached=len(rows),cleared=sum(r["cleared"] for r in rows),ties=sum(r["own"]==r["opponent"] for r in rows),
                scope="Original 40-card Runecraft and Dragon lists, no imports. Actors use a prescribed keep/play/pass policy to seek an evolvable source opposite an eligible unprotected body. Rates are conditional on this policy and do not estimate PPO prevalence.",cases=rows)


def main():
    p=argparse.ArgumentParser();p.add_argument("--draws",type=int,default=2400);p.add_argument("--normal",type=int,default=512);p.add_argument("--out",required=True,type=Path);a=p.parse_args()
    core=load_engine();root=core_root()
    decks=json.loads((root/"data/decks/fixtures.json").read_bytes());by={r["card_id"]:r for r in json.loads((root/"data/bundle.json").read_bytes())["cards"]}
    home=next(d for d in decks if d["class_id"]==3);away=next(d for d in decks if d["class_id"]==4)
    study=constructed(core,away,home,by,a.draws)
    natural=constructed_matches(core,home,away,by,a.normal)
    atomic_json(a.out,dict(constructed=study,normal=natural,binding=sha(core.__file__),source="https://shadowverse-wb.com/ja/deck/cardslist/card/?card_id=10502120",
        scope="The decision to evolve is precommitted in the uncertain-hand experiment. Hidden labels are read only by the auditor. An observable conditional outcome can reveal an inequality on printed costs, and it does not disclose which cards satisfy it. An empty enemy board provides no such result under this engine's event contract."))


if __name__=="__main__":main()
