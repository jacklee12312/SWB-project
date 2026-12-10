"""Replay identical legal trajectories on two independently loaded observation builds."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from evaluate import load_weights, observation_width
from model import card_features
from runtime import Matches, core_root,sha
from train import atomic_json


def record(path,agent,trials,device="cpu"):
    root=core_root();decks=json.loads((root/"data/decks/fixtures.json").read_bytes())
    pairs=[(i,j) for i in range(7) for j in range(7)]
    env=Matches(31471,49,3,pairs=pairs,observation_version=6)
    rng=np.random.default_rng(177341);torch.manual_seed(77311);torch.set_num_threads(2)
    model=None
    if agent!="uniform":
        printed=card_features(json.loads((root/"data/bundle.json").read_bytes()))
        model,_=load_weights(Path(agent),printed,device)
    history=[];hand=[];done_count=np.zeros(49,dtype=int);digest=hashlib.sha256()
    # Each native game has a 2,000-command horizon. Eight successive games in
    # a single slot can legally require more than 4,000 commands in aggregate.
    for t in range(2000*trials):
        if np.all(done_count>=trials):break
        if model is None:
            actions=(rng.random(env.mask.shape)*env.mask).argmax(1)
        else:
            with torch.inference_mode():
                o=torch.from_numpy(env.obs[:,:observation_width(model)]).to(device)
                logits,_=model(o)
                dist=torch.distributions.Categorical(logits=logits.cpu().masked_fill(~torch.from_numpy(env.mask).bool(),-1e9))
                actions=dist.sample().numpy()
        digest.update(env.mask.tobytes());digest.update(env.seat.tobytes())
        history.append(actions.astype(np.uint8));hand.append(env.obs[:,1024:1042].copy())
        env.step(actions.astype(np.int64));done_count+=env.done
        digest.update(env.done.tobytes());digest.update(env.reward.tobytes())
        if (t+1)%500==0:
            print("ticks",t+1,"finished per slot",int(done_count.min()),int(done_count.max()),flush=True)
    assert np.all(done_count>=trials)
    partial=path.with_suffix(".pending.npz")
    np.savez_compressed(partial,actions=np.stack(history),old_hand=np.stack(hand),trials=trials,inference_device=device,
        seed=31471,baseline_binding=sha(root/"python/swb_core.pyd"),agent=agent,agent_sha=sha(Path(agent)) if model else "",
        legal_actors_terminals_rewards_sha256=digest.hexdigest())
    partial.replace(path)


def summary(path,out):
    root=core_root();bank=np.load(path)
    pairs=[(i,j) for i in range(7) for j in range(7)]
    env=Matches(int(bank["seed"]),49,3,pairs=pairs,observation_version=6)
    deck=json.loads((root/"data/bundle.json").read_bytes())["cards"]
    ids=[0]+[c["card_id"] for c in deck]
    def cards(row):
        return Counter(ids[int(x)] for x in np.frombuffer(row.tobytes(),dtype="<u2") if x)
    old=np.asarray(bank["old_hand"]);trials=int(bank["trials"]);done_count=np.zeros(49,dtype=int)
    counts=Counter();old_only=Counter();new_only=Counter();changed_games=set();samples=[];digest=hashlib.sha256()
    for t,actions in enumerate(bank["actions"]):
        digest.update(env.mask.tobytes());digest.update(env.seat.tobytes())
        active=done_count<trials;counts["decisions"]+=int(active.sum())
        actual=env.obs[:,1024:1042]
        counts["with_either_known"]+=int((active & ((old[t]!=0).any(1)|(actual!=0).any(1))).sum())
        for j in np.flatnonzero(active & (old[t]!=actual).any(1)):
            before=cards(old[t,j]);after=cards(actual[j]);counts["different"]+=1
            changed_games.add((int(j),int(done_count[j])))
            removed=before-after;gained=after-before
            old_only.update(removed);new_only.update(gained)
            counts["old_only_on_this_decision"]+=bool(removed);counts["new_only_on_this_decision"]+=bool(gained)
            if len(samples)<12:
                samples.append(dict(step=t,pair=pairs[j],episode_seed=int(env.seeds[j]),actor=int(env.seat[j]),old=dict(before),revised=dict(after)))
        env.step(actions.astype(np.int64));done_count+=env.done
        digest.update(env.done.tobytes());digest.update(env.reward.tobytes())
    assert np.all(done_count>=trials)
    assert digest.hexdigest()==str(bank["legal_actors_terminals_rewards_sha256"])
    atomic_json(out,dict(agent=str(bank["agent"]),agent_sha=str(bank["agent_sha"]),games=49*trials,counts=dict(counts),
        games_with_changed_hand=len(changed_games),old_only_card_frequencies=dict(old_only),new_only_card_frequencies=dict(new_only),
        old_binding=str(bank["baseline_binding"]),new_binding=sha(root/"python/swb_core.pyd"),trace=path.name,trace_sha=sha(path),
        matched_legal_actors_terminals_rewards=digest.hexdigest(),examples=samples,
        scope="Seven fixed constructed decks, eight complete episodes per ordered pair by default. Every evaluated action is held fixed. A disagreement measures an input change; its frequency alone does not measure a causal effect on wins or the exact number of private-material disclosures."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--out",type=Path)
    p.add_argument("--agent",default="uniform");p.add_argument("--trials",type=int,default=8);p.add_argument("--device",default="cpu")
    args=p.parse_args()
    if args.out:summary(args.data,args.out)
    else:record(args.data,args.agent,args.trials,args.device)
