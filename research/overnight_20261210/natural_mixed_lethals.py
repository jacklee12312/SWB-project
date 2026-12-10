"""Search genuine constructed decisions for a win within four commands that attacks alone cannot achieve."""
import argparse
from collections import Counter, deque
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from evaluate import load_weights, observation_width
from model import card_features
from natural_tactics import normal
from runtime import core_root, load_engine, sha
from scripted import board_move
from train import atomic_json


def find_line(game,actor,depth,nodes,attack_only):
    queue=deque([(game,())]);visits=0
    while queue:
        parent,prefix=queue.popleft()
        # End-turn hands control over and cannot contribute to a win this turn.
        moves=[a for a in parent.legal_actions() if a!=0 and (not attack_only or 10<=a<40)]
        # At the same depth, examine immediate face attacks first. Never skip a viable attack
        # in the exhaustive negative control. Node exhaustion returns unknown.
        moves.sort(key=lambda a: 0 if 10<=a<40 and (a-10)%6==0 else 1 if 45<=a<=60 else 2)
        for action in moves:
            if visits>=nodes:return None,visits,True
            child=parent.clone_game();reward,done,cut=child.step(action);visits+=1
            path=prefix+(action,)
            if done or cut:
                if child.winner==actor:return path,visits,False
            elif len(path)<depth and child.decision_player==actor:
                queue.append((child,path))
    return None,visits,False


def collect(out,behavior,repeats,first=0):
    core=load_engine();root=core_root();decks=json.loads((root/"data/decks/fixtures.json").read_bytes())
    stats=Counter();records=[]
    for trial in range(first,first+repeats):
        for own in range(7):
            for opp in range(7):
                seed=14389271+trial*11027+own*193+opp
                g=normal(core,decks,own,opp,seed)
                rng=np.random.default_rng(seed+339)
                prefix=[];used=set()
                stats["games"]+=1
                for _ in range(2000):
                    actor=g.decision_player;legal=g.legal_actions()
                    ob=np.frombuffer(g.observation_v6(),np.uint8);turn=int(ob[0])
                    nonattack=any(1<=a<10 or 40<=a<45 or a>=63 for a in legal)
                    if (0 in legal and nonattack and ob[5]<=10 and (actor,turn) not in used and len(used)<8):
                        used.add((actor,turn));stats["candidate_main_decisions"]+=1
                        attack,visits,cap=find_line(g,actor,4,500,True)
                        stats["attack_nodes"]+=visits
                        if cap:stats["attack_budget_unknown"]+=1
                        elif attack:stats["attack_already_solves"]+=1
                        else:
                            line,visits,cap=find_line(g,actor,4,420,False)
                            stats["mixed_nodes"]+=visits
                            if cap:stats["mixed_budget_unknown"]+=1
                            elif line:
                                assert any(not 10<=a<40 for a in line)
                                game=g.clone_game()
                                for a in line:
                                    assert game.decision_player==actor and game.mask()[a]
                                    game.step(a)
                                assert game.winner==actor
                                records.append(dict(trial=trial,own=own,opponent=opp,seed=seed,actor=actor,
                                    prefix=prefix.copy(),witness=list(line),hp=int(ob[5]),turn=turn,
                                    view_sha=hashlib.sha256(ob).hexdigest(),mask_sha=hashlib.sha256(g.mask()).hexdigest()))
                                stats["accepted"]+=1
                                break
                            else:stats["mixed_exhaustive_negative"]+=1
                    a=int(rng.choice(legal)) if behavior=="uniform" else board_move(ob,legal,rng)
                    prefix.append(a);_,done,cut=g.step(a)
                    if done or cut:break
        print(behavior,trial+1,"games",stats["games"],"accepted",len(records),flush=True)
    assert len(records)==stats["accepted"]
    atomic_json(out,dict(behavior=behavior,statistics=dict(stats),cases=records,binding=sha(root/"python/swb_core.pyd"),
        scope="First witnessed mixed-action lethal per normal game on a fixed trajectory. Search up to four commands with no handoff or End Turn. Exhaust attack-only possibilities within the same depth, skip uncertain attack-only negatives, then look for any winning line including at least one other action. Up to eight examined main decisions per game, at most once per turn and seat, enemy HP at most ten. Solvability is certified in the actual seeded world only. The selection and bounded search do not estimate the frequency of all possible lethals."))


def evaluate(parts,checkpoint,out):
    core=load_engine();root=core_root();decks=json.loads((root/"data/decks/fixtures.json").read_bytes())
    bundle=json.loads((root/"data/bundle.json").read_bytes());torch.set_num_threads(2)
    model,upd=load_weights(checkpoint,card_features(bundle),"cpu")
    records=[]
    for part in parts:
        bank=json.loads(part.read_bytes());assert bank["binding"]==sha(root/"python/swb_core.pyd")
        records.extend(r|dict(behavior=bank["behavior"]) for r in bank["cases"])
    results=[]
    for start in range(0,len(records),48):
        work=records[start:start+48];games=[];paths=[[] for _ in work];active=set(range(len(work)))
        for r in work:
            g=normal(core,decks,r["own"],r["opponent"],r["seed"])
            for a in r["prefix"]:g.step(a)
            assert hashlib.sha256(g.observation_v6()).hexdigest()==r["view_sha"] and hashlib.sha256(g.mask()).hexdigest()==r["mask_sha"]
            games.append(g)
        for _ in range(8):
            if not active:break
            indices=sorted(active)
            views=np.stack([np.frombuffer(games[j].observation_v6(),np.uint8)[:observation_width(model)] for j in indices])
            masks=np.stack([np.frombuffer(games[j].mask(),np.uint8) for j in indices])
            with torch.inference_mode():
                logits,_=model(torch.from_numpy(views))
                choices=logits.masked_fill(~torch.from_numpy(masks).bool(),-1e9).argmax(1).tolist()
            for j,action in zip(indices,choices):
                g=games[j];paths[j].append(action);_,done,cut=g.step(action)
                if done or cut or g.decision_player!=work[j]["actor"]:active.remove(j)
        for j,r in enumerate(work):
            g=games[j];won=g.winner==r["actor"]
            results.append({k:r[k] for k in ("behavior","own","opponent","seed","actor","witness")}|dict(
                won=won,policy_actions=paths[j],matched_first_witness=paths[j][0]==r["witness"][0]))
    stats={}
    for name,rows in [("all",results)]+[(k,[r for r in results if r["behavior"]==k]) for k in ("uniform","board")]:
        stats[name]=dict(cases=len(rows),won=sum(r["won"] for r in rows),score=float(np.mean([r["won"] for r in rows])) if rows else None)
    atomic_json(out,dict(update=upd,checkpoint_sha=sha(checkpoint),sources=[dict(name=p.name,sha=sha(p)) for p in parts],
        binding=sha(root/"python/swb_core.pyd"),summary=stats,cases=results,
        scope="Greedy frozen policy sees only its acting view and legal mask, may take any action sequence of at most eight commands before passing. The witness used for selecting puzzles is never fed to the policy. Multiple successful lines may exist."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True,type=Path);p.add_argument("--behavior",choices=("uniform","board"))
    p.add_argument("--repeats",type=int,default=8);p.add_argument("--first",type=int,default=0);p.add_argument("--parts",type=Path,nargs="+")
    p.add_argument("--checkpoint",type=Path)
    a=p.parse_args()
    if a.checkpoint:evaluate(a.parts,a.checkpoint,a.out)
    else:collect(a.out,a.behavior,a.repeats,a.first)
