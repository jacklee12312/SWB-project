"""Label normal low-health decisions with bounded search, preserving unresolved actions."""
import argparse
from collections import Counter,deque
import json
from pathlib import Path
import numpy as np
from natural_tactics import normal
from runtime import core_root,load_engine,sha
from scripted import board_move
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


def eligible(obs,mask):
    return bool(obs[1]==1 and obs[5]<=10 and mask[0] and sum(mask)>1)


def priority(a):
    return (not (10<=a<40 and (a-10)%6==0),not (45<=a<61),a==0,a)


def root_label(g,actor,action,limit):
    queue=deque([(g,[action])]);visits=0
    while queue:
        parent,path=queue.popleft();child=parent.clone_game();move=path[-1]
        _,done,cut=child.step(move);visits+=1
        if done or cut:
            if child.winner==actor:return 1,path,visits
        elif len(path)<4 and move!=0 and child.decision_player==actor:
            for a in sorted(child.legal_actions(),key=priority):queue.append((child,path+[a]))
        if visits>=limit and queue:return -1,None,visits
    return 0,None,visits


def no_new_random_or_draw(g,actor,line,original_rng,events):
    w=g.clone_game()
    for a in line:w.step(a)
    assert w.winner==actor
    future=json.loads(w.player_information(actor))["observed_events"][events:]
    reveals=any(e["kind"] in ("card_drawn","card_burned","hand_transformed","card_added_to_deck","card_returned_to_deck") for e in future)
    return not reveals and json.loads(w.fingerprint())["rng_state"]==original_rng


def run(split):
    core=load_engine();root=core_root();fixtures=json.loads((root/"data/decks/fixtures.json").read_bytes())
    trials={"train":range(0,16),"development":range(16,20),"heldout":range(20,28)}[split]
    cases=[];inputs=[];masks=[];labels=[];certain=[];stats=Counter()
    for trial in trials:
        for i in range(7):
            for j in range(7):
                seat_seed=18917301+trial*11321+i*181+j
                g=normal(core,fixtures,i,j,seat_seed);rng=np.random.default_rng(seat_seed+811)
                behavior="board" if (trial+i+j)%2 else "uniform"
                used=set();prefix=[];stats["normal_resets"]+=1
                for _ in range(2000):
                    actor=g.decision_player;mask=np.frombuffer(g.mask(),np.uint8);obs=np.frombuffer(g.observation_v8(),np.uint8)
                    turn=int(obs[0]);legal=np.flatnonzero(mask)
                    if eligible(obs,mask) and (actor,turn) not in used:
                        used.add((actor,turn));arr=np.full(112,-2,np.int8);solid=np.zeros(112,np.uint8);witness={}
                        rg=json.loads(g.fingerprint())["rng_state"];ev=len(json.loads(g.player_information(actor))["observed_events"])
                        for a in legal:
                            tag,line,n=root_label(g,actor,int(a),320);arr[a]=tag;stats["native_search_edges"]+=n
                            if line:
                                solid[a]=int(no_new_random_or_draw(g,actor,line,rg,ev));witness[str(a)]=line
                        positive=bool((arr==1).any());unknown=bool((arr==-1).any());stats["roots"]+=1
                        stats["roots_with_witness"]+=positive;stats["roots_with_stable_witness"]+=bool(solid.any())
                        stats["exhaustive_negatives"]+=not positive and not unknown;stats["unknown_without_witness"]+=not positive and unknown
                        cases.append(dict(seed=seat_seed,trial=trial,own=i,opponent=j,actor=actor,behavior=behavior,prefix=prefix.copy(),witness=witness))
                        inputs.append(obs.copy());masks.append(mask.copy());labels.append(arr);certain.append(solid)
                        if len(used)==2:break
                    move=int(rng.choice(legal)) if behavior=="uniform" else board_move(obs,legal,rng)
                    prefix.append(move);_,d,c=g.step(move)
                    if d or c:break
        print(trial,len(cases),stats["native_search_edges"],flush=True)
    dataset=RAW/f"tactical-teacher-{split}.npz"
    np.savez_compressed(dataset,obs=np.stack(inputs),mask=np.stack(masks),labels=np.stack(labels),stable=np.stack(certain))
    atomic_json(RAW/f"tactical-teacher-{split}.json",dict(binding=sha(core.__file__),dataset=sha(dataset),stats=dict(stats),cases=cases,
        scope="First two distinct acting-seat/turn main decisions per regular game with enemy health at most ten and at least two legal actions, including pass. No inclusion based on later success. Each legal first move gets its own 320 exact native transition budget through depth four, no handoff and no continuation after END. Labels: proven win=1, exhaustive no win=0, queue remained when capped=-1, illegal=-2. A stable witness consumed no future RNG and emitted no listed draw/hand-transform/deck-change event; this conservative signal does not establish invariance to all opponent secrets."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--split",required=True,choices=("train","development","heldout"));run(p.parse_args().split)
