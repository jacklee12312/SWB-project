"""Compare two frozen rules builds using the same constructed games and decision RNG."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from natural_tactics import normal
from runtime import core_root, load_engine, sha
from scripted import board_move
from train import atomic_json


def digest(data):
    return int.from_bytes(hashlib.blake2b(data,digest_size=8).digest(),"little")


def collect(out,behavior,repeats):
    root=core_root();core=load_engine()
    decks=json.loads((root/"data/decks/fixtures.json").read_bytes())
    steps=[];cases=[]
    for rep in range(repeats):
        for own in range(7):
            for opp in range(7):
                seed=29979171+rep*10007+own*109+opp
                g=normal(core,decks,own,opp,seed)
                streams=[np.random.default_rng(np.random.SeedSequence([seed,player,3191])) for player in range(2)]
                for step in range(2000):
                    player=g.decision_player;mask=g.mask();legal=g.legal_actions()
                    obs=np.frombuffer(g.observation_v6(),np.uint8);board=obs[104:224].reshape(10,12)
                    ready=(board[:,7]&16)!=0;kw=(board[:,5]&64)!=0
                    stale=bool((kw&~ready).any());stack=False
                    if ready.any():
                        visible=json.loads(g.player_information(player))
                        stack=any(u.get("barrier",0)>1 for key in ("self","opponent") for u in visible[key]["board"])
                    action=board_move(obs,legal,streams[player]) if behavior=="board" else int(streams[player].choice(legal))
                    # Public body identities, current health/attack, board order and leader health.
                    # Deliberately exclude Barrier and legal actions from this physical outcome digest.
                    bodies=digest(obs[4:6].tobytes()+board[:,:5].tobytes())
                    steps.append((len(cases),step,player,action,bodies,digest(mask),stale,stack))
                    reward,done,cut=g.step(action)
                    if done or cut:
                        score=.5 if reward==0 else float((reward>0)==(player==0))
                        cases.append((rep,own,opp,seed,score,step+1,int(cut)))
                        break
                else:raise ValueError("unfinished game")
        print(behavior,rep+1,"repeats",len(cases),"games",flush=True)
    dtype=[("case","<u4"),("index","<u2"),("actor","u1"),("action","u1"),("bodies","<u8"),("mask","<u8"),("stale","?"),("stack","?")]
    case_dt=[("rep","<u2"),("own","u1"),("opp","u1"),("seed","<u8"),("score","<f4"),("length","<u2"),("cut","?")]
    np.savez_compressed(out,steps=np.array(steps,dtype),cases=np.array(cases,case_dt),binding=sha(root/"python/swb_core.pyd"),
                        behavior=behavior,scripted_sha=sha(Path(__file__).with_name("scripted.py")))


def compare(before,after,out):
    with np.load(before) as a,np.load(after) as b:
        assert str(a["behavior"])==str(b["behavior"]) and str(a["scripted_sha"])==str(b["scripted_sha"])
        x,y=a["steps"],b["steps"];px,py=a["cases"],b["cases"]
        assert np.array_equal(px[["rep","own","opp","seed"]],py[["rep","own","opp","seed"]])
        def counts(steps,flag):
            return dict(decisions=int(steps[flag].sum()),games=int(len(np.unique(steps["case"][steps[flag]]))))
        stats=Counter();examples=[]
        for i in range(len(px)):
            old=x[x["case"]==i];new=y[y["case"]==i];n=min(len(old),len(new))
            def first(fields):
                where=np.flatnonzero(old[:n][fields]!=new[:n][fields])
                return int(where[0]) if where.size else n
            action=first(["actor","action"]);hp=first("bodies");mask=first("mask")
            if hp<n:stats["any_body_or_hp_difference"]+=1
            if hp<n and hp<=action:stats["body_or_hp_difference_with_matching_prior_actions"]+=1
            if action<n:stats["action_sequence_diverges"]+=1
            if mask<n:stats["legal_mask_diverges"]+=1
            if px[i]["score"]!=py[i]["score"]:stats["seat0_outcome_changes"]+=1
            if len(old)!=len(new):stats["duration_changes"]+=1
            if (hp<n or action<n) and len(examples)<12:
                examples.append(dict(seed=int(px[i]["seed"]),own=int(px[i]["own"]),opponent=int(px[i]["opp"]),
                                     first_public_body_or_hp=hp if hp<n else None,first_action=action if action<n else None,
                                     first_mask=mask if mask<n else None,old_score=float(px[i]["score"]),new_score=float(py[i]["score"])))
        atomic_json(out,dict(games=len(px),old_decisions=len(x),new_decisions=len(y),compared=dict(stats),
            old_stacked=counts(x,"stack"),new_stacked=counts(y,"stack"),old_spent_keyword_still_displayed=counts(x,"stale"),
            new_spent_keyword_still_displayed=counts(y,"stale"),old_capped=int(px["cut"].sum()),new_capped=int(py["cut"].sum()),
            behavior=str(a["behavior"]),bindings=[str(a["binding"]),str(b["binding"])],sources=[dict(name=f.name,sha=sha(f)) for f in (before,after)],examples=examples,
            scope="Normal game reset, seven deck fixtures and all ordered pairs. Same separate per-seat decision RNG on both builds. No anti-loop mask. The stale marker identifies a visible Barrier keyword on a follower with zero ready charges. Physical differences cover leader life and body identity, attack and health, and are counted separately from keyword/charge display changes."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True)
    p.add_argument("--behavior",choices=["uniform","board"]);p.add_argument("--repeats",type=int,default=8)
    p.add_argument("--before",type=Path);p.add_argument("--after",type=Path)
    args=p.parse_args()
    if args.before:compare(args.before,args.after,args.out)
    else:collect(args.out,args.behavior,args.repeats)
