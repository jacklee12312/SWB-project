"""Count real attacks with legal same-identity alternatives and retention to the next opposing choice."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from runtime import core_root,load_engine,sha
from train import atomic_json


def events(game,viewer):
    return json.loads(game.player_information(viewer))["observed_events"]


def run(bank_path,out):
    core=load_engine();root=core_root()
    decks=json.loads((root/"data/decks/fixtures.json").read_bytes())
    bank=np.load(bank_path);actions=bank["actions"];n=actions.shape[1]
    pairs=[(i,j) for i in range(7) for j in range(7)];assert len(pairs)==n
    total=Counter();source=Counter();target=Counter();retention=Counter();ages=Counter()
    examples=[];by_pair=[];behavior=str(bank["agent"]);trials=int(bank["trials"])
    for col,(i,j) in enumerate(pairs):
        base=int(bank["seed"])*100003+col
        p,q=decks[i],decks[j]
        g=core.Game(p["card_ids"],p["class_id"],q["card_ids"],q["class_id"],base);g.set_pov_recording(True);g.reset(base)
        completed=0;pending=[[],[]];tagged=False;counts=Counter()
        for t,action in enumerate(actions[:,col]):
            a=int(action);actor=g.decision_player;mask=np.frombuffer(g.mask(),np.uint8)
            assert mask[a];total["decisions"]+=1
            if pending[actor] and mask.sum()>1:
                history=events(g,actor)
                packed=g.observation_v6(actor)
                for index,roles,ss,ts in pending[actor]:
                    age=len(history)-index;ages[age]+=1
                    assert history[index]["kind"]=="attack_declared" and age>=1
                    if age<=32:
                        row=packed[1408+12*(age-1):1420+12*(age-1)]
                        assert row[0]==10 and row[10]==ss+1 and row[11]==ts,(age,ss,ts,list(row))
                    opponent_attack_rank=sum(e['kind']=='attack_declared' and e['owner']==1 for e in history[index:])
                    assert opponent_attack_rank>=1
                    for role in (*roles,"any"):
                        retention[role+"_to_choice"]+=1
                        for keep in (1,2,4,8):
                            if opponent_attack_rank<=keep:retention[f"{role}_in_last_{keep}_enemy_attacks"]+=1
                        if age<=16 or opponent_attack_rank<=4:retention[role+"_in_H16_plus_4_enemy_attacks"]+=1
                        for horizon in (4,8,16,24,32):
                            if age<=horizon:retention[f"{role}_in_H{horizon}"]+=1
                pending[actor].clear()
            roles=[]
            if 10<=a<40:
                total["attacks"]+=1;counts["attacks"]+=1
                ob=g.observation_v6(actor)
                slots=np.frombuffer(ob[104:224],np.uint8).reshape(10,12)
                board=slots[:,0].astype(int)+256*slots[:,1].astype(int)
                ss,ts=divmod(a-10,6);assert board[ss]
                alt=[k for k in range(5) if k!=ss and board[k]==board[ss]]
                altlegal=[k for k in alt if mask[10+6*k+ts]]
                source["same_name_present"]+=bool(alt)
                if altlegal:
                    roles.append("source");source["same_name_legal_same_target"]+=1
                    source["same_board_bytes_legal"]+=any(np.array_equal(slots[ss],slots[k]) for k in altlegal)
                if ts:
                    total["unit_target_attacks"]+=1;assert board[4+ts]
                    same=[k for k in range(1,6) if k!=ts and board[4+k]==board[4+ts]]
                    other=[k for k in same if mask[10+6*ss+k]]
                    target["same_name_present"]+=bool(same)
                    if other:
                        roles.append("target");target["same_name_legal_same_source"]+=1
                        target["same_board_bytes_legal"]+=any(np.array_equal(slots[4+ts],slots[4+k]) for k in other)
            if roles:
                viewer=1-actor
                prior=len(events(g,viewer));tagged=True
                total["ambiguous_attacks"]+=1;counts["ambiguous_attacks"]+=1
                if len(roles)==2:total["both_roles"]+=1
            _,done,truncated=g.step(a)
            if roles:
                history=events(g,viewer)
                matches=[idx for idx in range(prior,len(history)) if history[idx]["kind"]=="attack_declared"]
                assert len(matches)==1 and history[matches[0]]["source_board_slot"]==ss
                assert history[matches[0]]["target_board_slot"]==(ts-1 if ts else None)
                pending[viewer].append((matches[0],tuple(roles),ss,ts))
                if len(examples)<12:
                    examples.append(dict(deck_pair=[i,j],seed=base+completed*n,step=t,action=a,roles=roles,
                                         attack_event=history[matches[0]]))
            if done or truncated:
                total["games"]+=1;total["games_with_ambiguous_attack"]+=tagged
                for side in pending:
                    retention["ended_before_next_opposing_choice"]+=len(side)
                    side.clear()
                completed+=1;tagged=False
                if completed>=trials:break
                g.reset(base+completed*n)
        assert completed==trials
        by_pair.append(dict(pair=[i,j],**counts))
    assert total["ambiguous_attacks"]==retention["any_to_choice"]+retention["ended_before_next_opposing_choice"]
    atomic_json(out,dict(behavior=behavior,trace_sha=sha(bank_path),binding_sha=sha(root/"python/swb_core.pyd"),counts=dict(total),
        source_ambiguity=dict(source),target_ambiguity=dict(target),retention=dict(retention),inclusive_event_age_histogram=dict(sorted(ages.items())),
        by_pair=by_pair,examples=examples,
        scope="One fixed policy action trace on seven ordinary 40-card decks. An alternative is another copy of the same printed identity capable of the same legal attack with the other endpoint held fixed. This measures available choices, not hidden-card signaling, causal value, or the probability of a full observation collision. Event age includes the declared attack; retention is evaluated at the observer's next decision with at least two legal actions."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    args=p.parse_args();run(args.data,args.out)
