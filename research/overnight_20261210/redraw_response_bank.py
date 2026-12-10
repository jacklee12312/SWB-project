"""Normal constructed games with an observable enemy redraw signal and real alternative main-phase plays."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np

from fusion_constructed import game
from runtime import core_root,load_engine,sha
from scripted import board_move
from train import atomic_json

LAB=Path(__file__).resolve().parent
RAW=LAB/"raw"
SEED_BASE=51347173
SPLITS={"train":(0,32),"development":(32,40),"heldout":(40,72)}


def choose(g,rng):
    legal=g.legal_actions()
    if len(legal)==1:return legal[0]
    return board_move(np.frombuffer(g.observation_v8(),np.uint8),legal,rng)


def root(core,decks,viewer,seed,cheap,history=None):
    g=game(core,decks,seed);randoms=[np.random.default_rng(np.random.SeedSequence([seed,seat,8317])) for seat in (0,1)]
    first=g.decision_player;redraw=None
    def step(move):
        if history is not None:
            deciding=g.decision_player==viewer
            history.append((deciding,hashlib.sha256(g.player_information(viewer).encode()).digest(),
                            hashlib.sha256(g.observation_v8(viewer)).digest(),g.mask() if deciding else None,
                            core.describe_action(g,move) if deciding and move is not None else None))
        if move is not None:g.step(move)
    for _ in range(2):
        actor=g.decision_player
        if actor==viewer:
            move=choose(g,randoms[actor])
        else:
            h=json.loads(g.player_information(actor))["self"]["hand"]
            mask=sum(1<<i for i,c in enumerate(h) if c["card"] not in cheap)
            move=45+mask;redraw=mask.bit_count()
        assert g.mask()[move]
        step(move)
    for n in range(150):
        if g.terminated or g.truncated:return "terminal_before_choice"
        z=g.observation_v8();actor=g.decision_player
        if z[0]>6:return "no_choice_first_six_turns"
        if actor==viewer:
            legal=g.legal_actions();by={}
            for a in legal:
                if 1<=a<=9:
                    # Identity deduplication uses just public, owner-visible hand slots.
                    desc=json.loads(core.describe_action(g,a))
                    if desc["type"]=="play":by.setdefault(desc["card"],a)
            if len(by)>=2:
                if hasattr(g,"public_redraw_counts"): assert g.public_redraw_counts(viewer)[1]==redraw
                step(None)
                return g,sorted(by.values()),redraw,int(first==viewer)
        step(choose(g,randoms[actor]))
    return "navigation_cutoff_before_root"


def terminal(g,viewer,seed,action):
    w=g.clone_game()
    randoms=[np.random.default_rng(np.random.SeedSequence([seed,seat,71639])) for seat in (0,1)]
    steps=0;a=action
    while steps<2000:
        assert w.mask()[a]
        w.step(a);steps+=1
        if w.terminated or w.truncated:
            return (.5 if w.winner not in (0,1) else float(w.winner==viewer)),steps,bool(w.truncated)
        a=choose(w,randoms[w.decision_player])
    raise RuntimeError("Terminal cutoff exceeded")


def run(split):
    core=load_engine();fixture=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
    bundle=json.loads((core_root()/"data/bundle.json").read_bytes())
    cheap={c["card_id"] for c in bundle["cards"] if c["card_type"]=="随从" and c["cost"]<=2}
    start,end=SPLITS[split];roll_ids=[];seeds=[];views=[];rows=[];counts=Counter();seedset=set()
    out=RAW/f"redraw-response-{split}.npz";progress=out.with_suffix(".progress.json")
    for roll in range(start,end):
        for own in range(7):
            for enemy in range(7):
                seed=SEED_BASE+roll*19289+own*277+enemy*13
                assert seed not in seedset;seedset.add(seed)
                for viewer in (0,1):
                    decks=[fixture[own],fixture[enemy]]
                    if viewer==1:decks.reverse()
                    r=root(core,decks,viewer,seed,cheap);counts["openings"]+=1
                    if isinstance(r,str):counts[r]+=1;continue
                    g,options,count,first=r;obs=g.observation_v8(viewer);assert obs[0]<=6
                    ys=[];lengths=[];truncated=[]
                    for a in options:
                        y,length,cut=terminal(g,viewer,seed,a);ys.append(y);lengths.append(length);truncated.append(cut)
                    roll_ids.append(roll);seeds.append(seed);views.append(np.frombuffer(obs,np.uint8).copy())
                    # Per-action terminal scores are never policy inputs.
                    rows.append(dict(own=own,enemy=enemy,enemy_class=fixture[enemy]["class_id"],viewer=viewer,first=first,
                                     seed=seed,turn=int(obs[0]),reported_count=count,actions=options,scores=ys,steps=lengths))
                    counts["roots"]+=1;counts["terminal_branches"]+=len(ys);counts["truncations"]+=sum(truncated)
                    counts["terminal_commands"]+=sum(lengths);counts["roots_with_different_winners"]+=max(ys)>min(ys)
        atomic_json(progress,dict(split=split,last_completed_roll=roll,counts=dict(counts)))
        print(split,roll,dict(counts),flush=True)
    np.savez_compressed(out,obs=np.stack(views),seed=seeds,roll=roll_ids)
    atomic_json(out.with_suffix(".json"),dict(split=split,fixture_sha=sha(core_root()/"data/decks/fixtures.json"),binding=sha(core.__file__),
          policy=sha(LAB/"scripted.py"),observations=sha(out),counts=dict(counts),rows=rows))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--split",choices=SPLITS,required=True);run(p.parse_args().split)
