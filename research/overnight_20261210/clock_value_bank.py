"""Common public decision points with exact observed terminal labels under two fixed behaviors."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from evaluate import load_weights,observation_width
from model import card_features
from natural_tactics import normal
from runtime import core_root,load_engine,sha
from scripted import board_move
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"
BANK=RAW/"clock-value-bank.npz"
META=RAW/"clock-value-bank.json"
PHASES=(1,4,8)
TARGETS=("command","turn","terminal")


def generate():
    core=load_engine();root=core_root()
    decks=json.loads((root/"data/decks/fixtures.json").read_bytes());views=[];rows=[];games=[]
    for behavior in ("uniform","board"):
        for trial in range(8):
            for i in range(7):
                for j in range(7):
                    seed=28792001+trial*10007+i*97+j
                    g=normal(core,decks,i,j,seed)
                    rng=np.random.default_rng(seed+383)
                    saved={}
                    for t in range(2000):
                        who=g.decision_player
                        v=g.observation_v6();o=np.frombuffer(v,np.uint8);legal=g.legal_actions()
                        turns=int(o[21])+int(o[22]);own_turns=int(o[21])
                        if o[1]==1 and len(legal)>1:
                            for k in PHASES:
                                if own_turns>=k and (who,k) not in saved:saved[who,k]=(t,turns,v)
                        a=int(rng.choice(legal)) if behavior=="uniform" else board_move(o,legal,rng)
                        reward,term,cut=g.step(a)
                        if term or cut:break
                    assert term or cut
                    game=len(games);games.append(dict(behavior=behavior,trial=trial,i=i,j=j,seed=seed,length=t+1,cut=bool(cut)))
                    for (actor,phase),(index,clock,packed) in saved.items():
                        outcome=float(reward if actor==who else -reward)
                        remaining_cmd=t-index;remaining_turns=turns-clock
                        assert 0<=remaining_turns<=remaining_cmd
                        views.append(np.frombuffer(packed,np.uint8));rows.append([game,actor,phase,remaining_cmd,remaining_turns,outcome])
    temp=BANK.with_suffix(".part")
    with temp.open("wb") as f:np.savez_compressed(f,obs=np.stack(views),outcomes=np.asarray(rows))
    os.replace(temp,BANK)
    atomic_json(META,dict(games=games,observations=len(rows),phases=PHASES,bank=sha(BANK),binding=sha(core.__file__),
        scope="For each observer take its first nonforced main-phase decision after 1, 4 and 8 own turns have started. Prefixes and future actions belong to one fixed uniform or scripted board behavior; future labels come from the actual terminal result, never model inputs. Missing late opportunities are unscored. Games share chance seeds between behaviors."))


def summarize(model_path):
    ck=Path(model_path)
    torch.set_num_threads(2);root=core_root();b=json.loads((root/"data/bundle.json").read_bytes())
    net,_=load_weights(ck,card_features(b),"cpu")
    metadata=json.loads(META.read_bytes());assert metadata["bank"]==sha(BANK)
    with np.load(BANK) as data:
        obs=data["obs"];r=data["outcomes"]
    n=observation_width(net);values=[]
    with torch.inference_mode():
        for start in range(0,len(r),64):values.extend(net(torch.from_numpy(obs[start:start+64,:n]))[1].tolist())
    values=np.array(values)
    y=r[:,5,None]*np.stack([.99**r[:,3],.99**r[:,4],np.ones(len(r))],axis=1)
    summary={};by_game={};games=metadata["games"]
    for behavior in ("uniform","board"):
        for phase in PHASES:
            table=np.zeros((7,7,8,3));counts=np.zeros((7,7,8))
            for idx,row in enumerate(r):
                g=games[int(row[0])]
                if g["behavior"]!=behavior or row[2]!=phase:continue
                key=(g["i"],g["j"],g["trial"]);counts[key]+=1
                table[key]+=(values[idx]-y[idx])**2
            tag=f"{behavior}-{phase}";table=table.reshape(49,8,3);counts=counts.reshape(49,8)
            scores=table.sum((0,1))/counts.sum()
            summary[tag]={"opportunities":int(counts.sum()),"mse":dict(zip(TARGETS,scores))}
            by_game[tag]=dict(squared_error=table.tolist(),n=counts.tolist())
    return dict(checkpoint_sha=sha(ck),bank=metadata["bank"],summary=summary,games=by_game)


def compare():
    inputs={k:RAW/f"clock-value-{k}.json" for k in ("command","turn")}
    if not all(p.is_file() for p in inputs.values()):return
    a,b=[json.loads(inputs[k].read_bytes()) for k in ("command","turn")]
    assert a["bank"]==b["bank"]
    results={};rng=np.random.default_rng(400919)
    draw=rng.integers(0,8,size=(3000,49,8));strata=np.arange(49)[None,:,None]
    for k,v in a["games"].items():
        counts=np.array(v["n"]);assert np.array_equal(counts,b["games"][k]["n"])
        diff=np.array(b["games"][k]["squared_error"])-np.array(v["squared_error"])
        point=diff.sum((0,1))/counts.sum();samples=diff[strata,draw].sum((1,2))/counts[strata,draw].sum((1,2))[:,None]
        results[k]={s:dict(turn_minus_command_critic_mse=float(point[i]),paired_95=np.quantile(samples[:,i],[.025,.975]).tolist()) for i,s in enumerate(TARGETS)}
    atomic_json(RAW/"clock-value-paired.json",dict(results=results,bank=a["bank"],
        scope="Identical samples, future policies and labels for both critic predictions. Tally squared error per observer opportunity; bootstrap whole games within ordered deck strata. Conditional on these checkpoints and the fixed behavioral distributions."))


def watch():
    from clock_training_study import END,PARENT
    if not BANK.exists():generate()
    if not (RAW/"clock-value-parent.json").is_file():atomic_json(RAW/"clock-value-parent.json",summarize(PARENT))
    while time.time()<END:
        admission=RAW/"clock-study-admission.json"
        if admission.is_file():
            a=json.loads(admission.read_bytes())
            if not a["admitted"]:return
            target=a["selected_updates"]
            for k in ("command","turn"):
                ck=RAW/("clock-ppo-"+k)/f"update-{target:07d}.pt";out=RAW/f"clock-value-{k}.json"
                if ck.is_file() and not out.is_file():atomic_json(out,summarize(ck))
            if all((RAW/f"clock-value-{k}.json").is_file() for k in ("command","turn")):compare();return
        time.sleep(45)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("generate","watch"));a=p.parse_args()
    (generate if a.action=="generate" else watch)()
