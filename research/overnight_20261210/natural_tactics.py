"""One-turn attack witnesses from ordinary constructed matches on held-out chance seeds."""
import argparse
from collections import Counter, defaultdict, deque
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from evaluate import load_weights, observation_for
from model import card_features
from runtime import core_root, load_engine, sha
from scripted import board_move
from train import atomic_json


def attacks(game):
    return [a for a in game.legal_actions() if 10<=a<40]


def winning_attacks(game, max_depth=4, max_nodes=500):
    actor=game.decision_player
    pending=deque([(game,())])
    visited=0
    while pending:
        parent,line=pending.popleft()
        for action in sorted(attacks(parent),key=lambda a:(a-10)%6):
            if visited>=max_nodes:
                return None,visited,True
            child=parent.clone_game()
            child.step(action)
            visited+=1
            path=line+(action,)
            if child.terminated:
                if child.winner==actor:
                    return path,visited,False
            elif child.decision_player==actor and len(path)<max_depth:
                pending.append((child,path))
    return None,visited,False


def normal(core,decks,i,j,seed):
    a,b=decks[i],decks[j]
    g=core.Game(a["card_ids"],a["class_id"],b["card_ids"],b["class_id"],seed)
    g.set_pov_recording(True)
    g.reset(seed)
    return g


def digest(arr):
    return hashlib.sha256(arr).hexdigest()


def collect(out, trials):
    core=load_engine()
    decks=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
    stats=Counter(); rows=[]
    for style in ("uniform","board"):
        for trial in range(trials):
            for i in range(len(decks)):
                for j in range(len(decks)):
                    seed=49106713+trial*20411+i*113+j+(10000019 if style=="board" else 0)
                    g=normal(core,decks,i,j,seed)
                    rng=np.random.default_rng(seed+191)
                    history=[];stats["games"]+=1
                    while not g.terminated and len(history)<2000:
                        obs=np.frombuffer(g.observation_v6(),np.uint8)
                        legal=np.asarray(g.legal_actions())
                        aa=legal[(legal>=10)&(legal<40)]
                        stats["trajectory_decisions"]+=1
                        # A cheap public filter limits work. Successful certificates use real resolution.
                        if len(aa) and len(legal)>1 and int(obs[5])<=12:
                            board=obs[104:164].reshape(5,12)
                            sources=np.unique((aa-10)//6)
                            if int(obs[5])<=sum(int(board[s,2]) for s in sources)+3:
                                line,n,limit=winning_attacks(g)
                                stats["searched"]+=1;stats["searched_children"]+=n;stats["search_budget_hits"]+=limit
                                if line:
                                    check=g.clone_game()
                                    actor=g.decision_player
                                    for a in line:
                                        assert a in attacks(check)
                                        check.step(a)
                                    assert check.terminated and check.winner==actor
                                    rows.append(dict(style=style,deck_indices=[i,j],seed=seed,prefix=history.copy(),
                                                     actor=actor,enemy_hp=int(obs[5]),v6_sha=digest(obs.tobytes()),
                                                     mask_sha=digest(g.mask()),shortest_attack_line=line,
                                                     has_face_at_root=any((a-10)%6==0 for a in aa)))
                                    stats["accepted"]+=1
                                    break
                        action=int(rng.choice(legal)) if style=="uniform" else board_move(obs,legal,rng)
                        history.append(action);g.step(action)
                    if len(history)>=2000 and not g.terminated:
                        stats["sampling_limit"]+=1
    if not rows:
        raise ValueError("No certified opportunities")
    counts=Counter((r["style"],len(r["shortest_attack_line"])) for r in rows)
    atomic_json(out,dict(trials_per_ordered_pair_and_behavior=trials,stats=dict(stats),
                         counts=[dict(behavior=k[0],shortest=k[1],games=v) for k,v in sorted(counts.items())],
                         env_bundle=sha(core_root()/"data/bundle.json"),cases=rows,
                         scope="Independent normal openings; first successfully certified opportunity per game, enemy HP at most 12 and public attack filter. BFS to four attack actions, 500 children per search. Each witness wins by this turn in the recorded seeded world. Hidden-trigger and chance dependence are not ruled out for all other possible worlds; no estimate of perfect play, general state prevalence or optimal regret."))


def evaluate(data,path,out):
    ds=json.loads(data.read_bytes());core=load_engine();torch.set_num_threads(2)
    decks=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
    printed=card_features(json.loads((core_root()/"data/bundle.json").read_bytes()))
    net,update=load_weights(path,printed,"cpu")
    completed=[]
    for start in range(0,len(ds["cases"]),48):
        cases=ds["cases"][start:start+48];games=[];done=[];moves=[[] for r in cases];wins=[False for r in cases]
        for row in cases:
            g=normal(core,decks,*row["deck_indices"],row["seed"])
            for a in row["prefix"]:
                g.step(a)
            assert row["actor"]==g.decision_player and digest(g.observation_v6())==row["v6_sha"] and digest(g.mask())==row["mask_sha"]
            games.append(g);done.append(False)
        for _ in range(8):
            ids=[i for i,v in enumerate(done) if not v]
            if not ids:
                break
            x=torch.from_numpy(np.stack([np.frombuffer(observation_for(games[i],net),np.uint8) for i in ids]))
            mask=torch.from_numpy(np.stack([np.frombuffer(games[i].mask(),np.uint8) for i in ids])).bool()
            with torch.inference_mode():
                scores,_=net(x)
                actions=scores.masked_fill(~mask,-torch.inf).argmax(1).tolist()
            for i,a in zip(ids,actions):
                g=games[i];g.step(a);moves[i].append(a)
                wins[i]=g.terminated and g.winner==cases[i]["actor"]
                done[i]=g.terminated or a==0 or g.decision_player!=cases[i]["actor"]
        for row,sequence,success in zip(cases,moves,wins):
            completed.append(dict(seed=row["seed"],style=row["style"],shortest=len(row["shortest_attack_line"]),
                                  has_face_at_root=row["has_face_at_root"],success=success,actions=sequence))
    by=defaultdict(list)
    for r in completed:
        for label in ("all",r["style"],"single_attack" if r["shortest"]==1 else "multiple_attacks",
                      "face_initially_legal" if r["has_face_at_root"] else "face_initially_blocked"):
            by[label].append(r["success"])
    atomic_json(out,dict(source=path.name,update=update,checkpoint_sha=sha(path),dataset_sha=sha(data),
                         summary={k:dict(solved=sum(v),cases=len(v),rate=sum(v)/len(v)) for k,v in by.items()},
                         cases=completed,scope="Deterministic greedy policy may use any legal action. Metric is a same-turn win within eight decisions on a frozen realized-world bank. No private input is supplied to the agent."))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--trials",type=int,default=8);p.add_argument("--data",type=Path);p.add_argument("--checkpoint",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.checkpoint:evaluate(a.data,a.checkpoint,a.out)
    else:collect(a.out,a.trials)
