"""Compare rule-memory demands under a uniform policy and sampled frozen PPO policies."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import numpy as np
import torch
from evaluate import load_weights,observation_width
from memory_audit import distribution
from model import card_features
from rule_audit import walk
from runtime import core_root,load_engine,sha
from train import atomic_json

def examine(checkpoint,out,trials):
    core=load_engine();root=core_root();bundle=json.loads((root/"data/bundle.json").read_bytes())
    decks=json.loads((root/"data/decks/fixtures.json").read_bytes())
    cards={c["card_id"]:c for c in bundle["cards"]};codes=[0]+list(cards)
    triggers=defaultdict(set)
    for item in bundle["rules"]:
        for node in walk(item):
            if node.get("kind")=="reanimate":triggers[item["card_id"]].add(node["amount"])
    torch.set_num_threads(2);net=None
    if checkpoint:net,_=load_weights(checkpoint,card_features(bundle),"cpu")
    version=max(5,getattr(net,"observation_version",4))
    stats=Counter();episodes=[]
    for t in range(trials):
        games=[];streams=[];game_counts=[]
        for i,da in enumerate(decks):
            for j,db in enumerate(decks):
                seed=183421+t*10007+i*7+j
                g=core.Game(da["card_ids"],da["class_id"],db["card_ids"],db["class_id"],seed)
                g.set_pov_recording(True);g.reset(seed)
                games.append(g);streams.append(np.random.default_rng(seed+191));game_counts.append(Counter())
        while True:
            active=[i for i,g in enumerate(games) if not g.terminated]
            if not active:break
            obs=np.stack([np.frombuffer(getattr(games[i],f"observation_v{version}")(),np.uint8) for i in active])
            mask=np.stack([np.frombuffer(games[i].mask(),np.uint8) for i in active])
            weights=mask.astype(np.float64)
            if net is not None:
                width=observation_width(net)
                with torch.inference_mode():
                    logit,_=net(torch.from_numpy(obs[:,:width]))
                    weights=logit.masked_fill(~torch.from_numpy(mask).bool(),-1e9).softmax(-1).numpy().astype(float)
            for ix,slot in enumerate(active):
                g=games[slot];z=obs[ix];ct=game_counts[slot];ct["decisions"]+=1
                a=int(streams[slot].choice(len(weights[ix]),p=weights[ix]/weights[ix].sum()))
                candidates={}
                for play in np.flatnonzero(mask[ix,1:10])+1:
                    offset=32+8*(play-1);idx=int(z[offset])+256*int(z[offset+1])
                    if codes[idx] in triggers:candidates[play]=triggers[codes[idx]]
                if candidates:
                    ct["eligible_decisions"]+=1;ct["chose_containing_card"]+=int(a in candidates)
                    events=json.loads(g.player_information(g.decision_player))["observed_events"]
                    def deaths(history):return [e["card"] for e in history if e["kind"]=="follower_destroyed" and e["owner"]==0]
                    grave=[]
                    for idx,hi,flags in z[304:400].reshape(32,3).tolist():
                        if flags&32 and 2<=(flags&7)<=4:grave.append(codes[idx+256*hi])
                    tail=[]
                    for idx,hi,count,more in z[2822:2886].reshape(16,4).tolist():
                        if idx or hi:tail.extend([codes[idx+256*hi]]*(count+256*more))
                    for lim in set().union(*candidates.values()):
                        ct["queries"]+=1;truth=distribution(deaths(events),cards,lim)
                        for key,pool in [("last_24_events",deaths(events[-24:])),("typed_32_graveyard",grave),("v5",tail)]:
                            ct[key+"_mismatches"]+=int(distribution(pool,cards,lim)!=truth)
                        ct["known_v5_omission"]+=int(np.any(z[2817:2822]))
                g.step(a)
        for slot,ct in enumerate(game_counts):
            stats.update(ct);episodes.append(dict(seed=183421+t*10007+slot,**ct))
    atomic_json(out,dict(policy="sampled frozen PPO" if checkpoint else "uniform legal",checkpoint=sha(checkpoint) if checkpoint else None,
                trials=trials,games=len(episodes),stats=dict(stats),per_game=episodes,seed=183421,
                definition="Both seats use the same specified policy; draws and policy sampling use matched initial chance seeds across policies."))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--checkpoint",type=Path);p.add_argument("--out",type=Path,required=True);p.add_argument("--trials",type=int,default=4)
    a=p.parse_args();examine(a.checkpoint,a.out,a.trials)
