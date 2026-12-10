"""Swap adjacent same-name attacks in real 40-card matches and follow both histories on identical legal actions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from runtime import core_root,load_engine,sha
from train import atomic_json


def view(g,p):
    state=json.loads(g.player_information(p))
    return state.pop("observed_events"),state


def without_slots(events):
    return [{k:v for k,v in e.items() if k not in ("source_board_slot","target_board_slot")} for e in events]


def current_without_attack_slots(ob):
    b=bytearray(ob)
    for i in range(32):
        k=1408+12*i
        if b[k]==10:b[k+10:k+12]=bytes(2)
    return b


def metrics(g,moves,actor,cap):
    left=g.clone_game();right=g.clone_game()
    for world,order in ((left,moves[:2]),(right,reversed(moves[:2]))):
        for a in order:
            if world.terminated or world.decision_player!=actor or not world.mask()[a]:return "reverse_illegal",None
            world.step(a)
        if world.terminated:return "ends_on_attack",None
    observer=1-actor
    el,x=view(left,observer);er,y=view(right,observer)
    if not (x==y and el!=er and without_slots(el)==without_slots(er)):
        return "other_disclosures_differ",None
    before=left.observation_v6(observer);other=right.observation_v6(observer)
    if before==other or current_without_attack_slots(before)!=current_without_attack_slots(other):
        return "other_input_or_already_expired",None
    info=dict(first_opportunity=None,first_equal_H24=None,first_equal_full32=None,checked=0)
    for k in range(2,min(len(moves),cap+3)):
        if left.terminated or right.terminated:break
        if left.mask()!=right.mask() or left.decision_player!=right.decision_player:return "continuation_mismatch",None
        mask=left.mask();current=left.decision_player
        if current==observer and sum(mask)>1:
            p=left.observation_v6(observer);q=right.observation_v6(observer)
            obsstep=k-2
            if info["first_opportunity"] is None:info["first_opportunity"]=obsstep
            info["checked"]+=1
            if p[:1696]+p[1792:]==q[:1696]+q[1792:] and info["first_equal_H24"] is None:
                info["first_equal_H24"]=obsstep
            if p==q:
                ef,vf=view(left,observer);eg,vg=view(right,observer)
                if vf!=vg or without_slots(ef)!=without_slots(eg) or ef==eg:return "other_disclosures_differ",None
                info["first_equal_full32"]=obsstep
                info["packed_sha_when_equal"]=hashlib.sha256(p).hexdigest()
                info["common_mask_sha"]=hashlib.sha256(mask).hexdigest()
                info["retained_original_slots"]=[[e["source_board_slot"] for e in rows if e["kind"]=="attack_declared" and e["owner"]==1][-2:] for rows in (el,er)]
                break
        a=moves[k]
        if not mask[a]:return "continuation_illegal",None
        u=left.step(a);v=right.step(a)
        if u!=v:return "continuation_mismatch",None
    return "slot_only_twins",info


def run(bank_path,out,cap):
    core=load_engine();root=core_root();decks=json.loads((root/"data/decks/fixtures.json").read_bytes())
    bank=np.load(bank_path);actions=bank["actions"];n=actions.shape[1];trials=int(bank["trials"])
    pairs=[(i,j) for i in range(7) for j in range(7)];counts=Counter();hist=Counter();examples=[];games_with=set()
    for col,(i,j) in enumerate(pairs):
        base=int(bank["seed"])*100003+col
        d,f=decks[i],decks[j];g=core.Game(d["card_ids"],d["class_id"],f["card_ids"],f["class_id"],base);g.set_pov_recording(True);g.reset(base)
        seq=list(map(int,actions[:,col]));game_start=0;completed=0
        for t,a in enumerate(seq):
            actor=g.decision_player;assert g.mask()[a]
            b=seq[t+1] if t+1<len(seq) else 0
            if 10<=a<40 and 10<=b<40 and a!=b and (a-b)%6==0 and g.mask()[b]:
                board=g.observation_v6()[104:164]
                s=(a-10)//6;r=(b-10)//6
                if board[12*s:12*s+2]==board[12*r:12*r+2]:
                    counts["printed_identity_candidates"]+=1
                    status,result=metrics(g,seq[t:t+cap+3],actor,cap)
                    counts[status]+=1
                    if result:
                        for k in ("first_opportunity","first_equal_H24","first_equal_full32"):
                            counts[k]+=result[k] is not None
                        if result["first_equal_full32"] is not None:
                            delay=result["first_equal_full32"];hist[delay]+=1
                            seed=base+completed*n;games_with.add((col,seed))
                            if len(examples)<8:
                                examples.append(dict(deck_pair=[i,j],seed=seed,actor=actor,game_prefix=seq[game_start:t],
                                    order=[a,b],alternative=[b,a],shared_followup=seq[t+2:t+2+delay],evidence=result))
            _,done,truncated=g.step(a)
            if done or truncated:
                completed+=1;counts["games"]+=1;game_start=t+1
                if completed>=trials:break
                g.reset(base+completed*n)
        assert completed==trials
    atomic_json(out,dict(behavior=str(bank["agent"]),source_trace=bank_path.name,trace_sha=sha(bank_path),binding=sha(root/"python/swb_core.pyd"),
        continuation_cap=cap,counts=dict(counts),games_with_full32_collision=len(games_with),decisions_until_full32_collision=dict(sorted(hist.items())),examples=examples,
        scope="Select adjacent distinct attackers with the same printed identity and same original target, both initially legal. Retain pairs with identical current audit and public event sequence after removing only attack slots. Follow the original actions for at most the declared bound. A collision requires the observer to have an actionable choice with exactly equal entire packed inputs, legal masks and snapshots, while the older public attack slots remain different in the historical audit. No outcome advantage is inferred from ordinary-play collisions."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--cap",type=int,default=48)
    args=p.parse_args();run(args.data,args.out,args.cap)
