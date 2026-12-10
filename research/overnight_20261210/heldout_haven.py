"""Evaluate transfer to an archived legal Haven deck absent from all seven PPO training decks."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from evaluate import load_weights
from model import card_features
from runtime import Matches,core_root,load_engine,sha
from scripted import board_move
from train import atomic_json

LAB=Path(__file__).resolve().parent
def decks_and_provenance():
    sources=[LAB.parents[1]/"data/reports"/(n+".json") for n in
             ("ppo_haven_specialist_8deck_1200k_training","ppo_haven_specialist_8deck_10k_benchmark","ppo_evolve_haven_entity_action_4m_training")]
    originals=[json.loads(p.read_bytes())["training_deck"] for p in sources]
    ref=originals[0];assert all((d["class_id"],d["card_ids"])==(ref["class_id"],ref["card_ids"]) for d in originals)
    decks=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
    training={cid for d in decks for cid in d["card_ids"]}
    held=set(ref["card_ids"]);assert len(ref["card_ids"])==40 and ref["class_id"] not in {d["class_id"] for d in decks}
    core=load_engine()
    # Constructor paths perform the normal native deck-construction checks.
    core.Game(ref["card_ids"],6,ref["card_ids"],6,91821)
    matches=Matches(91821,1,1,pairs=[(7,7)],deck_definitions=decks+[ref])
    assert matches.mask.any()
    return decks+[ref],dict(name=ref["name"],class_id=ref["class_id"],deck_size=len(ref["card_ids"]),
          unique=len(held),unique_absent_from_training_lists=len(held-training),new_ids=sorted(held-training),
          archive_hashes={p.relative_to(LAB.parents[1]).as_posix():sha(p) for p in sources},
          ordered_deck_sha=hashlib.sha256(json.dumps(ref["card_ids"],separators=(",",":")).encode()).hexdigest())

def qualify(out):
    defs,source=decks_and_provenance();core=load_engine();checked=games=0
    for trial in range(4):
        pairs=[(7,i) for i in range(7)]+[(i,7) for i in range(7)]+[(7,7)]
        seeds=[819799+trial*509+i for i in range(len(pairs))]
        batch=Matches(81,len(pairs),2,pairs=pairs,seeds=seeds,observation_version=5,deck_definitions=defs)
        games_native=[]
        for (a,b),seed in zip(pairs,seeds):
            x,y=defs[a],defs[b];g=core.Game(x["card_ids"],x["class_id"],y["card_ids"],y["class_id"],seed)
            g.set_pov_recording(True);g.reset(seed);games_native.append(g)
        rng=np.random.default_rng(71231+trial);active=np.ones(len(pairs),bool)
        while active.any():
            act=(rng.random(batch.mask.shape)*batch.mask).argmax(1).astype(np.int64);expected={}
            for i in np.flatnonzero(active):
                g=games_native[i]
                assert g.observation_v5()==batch.obs[i].tobytes() and g.mask()==batch.mask[i].tobytes() and g.decision_player==batch.seat[i]
                reward,done,trunc=g.step(int(act[i]));expected[i]=(reward,done or trunc);checked+=1
            batch.step(act)
            for i,(reward,done) in expected.items():
                assert reward==batch.reward[i] and done==bool(batch.done[i])
                if done:games+=1;active[i]=False
    atomic_json(out,dict(provenance=source,matched_games=games,matched_decisions=checked,api_mismatches=0,
          scope="Construction and replay in the research engine. This does not certify every printed ability of the unfamiliar cards."))

def evaluate(checkpoint,out,trials):
    defs,source=decks_and_provenance();bundle=json.loads((core_root()/"data/bundle.json").read_bytes())
    torch.set_num_threads(2);model,update=load_weights(checkpoint,card_features(bundle),"cpu")
    jobs=[]
    for trial in range(trials):
        for familiar in range(7):
            seed=9272611+10007*trial+familiar
            for held_seat in (0,1):
                for plays_haven in (False,True):
                    jobs.append((familiar,seed,held_seat,plays_haven))
    rows=[]
    for start in range(0,len(jobs),56):
        subset=jobs[start:start+56];n=len(subset)
        pairs=[(7,f) if hs==0 else (f,7) for f,s,hs,ph in subset];seeds=[s for f,s,hs,ph in subset]
        seats=np.array([hs if ph else 1-hs for f,s,hs,ph in subset]);rng=[np.random.default_rng(s+9017) for s in seeds]
        env=Matches(81,n,4,pairs=pairs,seeds=seeds,deck_definitions=defs,observation_version=getattr(model,"observation_version",4))
        active=np.ones(n,bool)
        for step in range(2000):
            if not active.any():break
            before=env.seat.copy();actions=env.mask.argmax(1).astype(np.int64)
            own=np.flatnonzero(active&(before==seats))
            if len(own):
                with torch.inference_mode():scores,_=model(torch.from_numpy(env.obs[own]))
                actions[own]=scores.masked_fill(~torch.from_numpy(env.mask[own]).bool(),-1e9).argmax(-1).numpy()
            for i in np.flatnonzero(active&(before!=seats)):
                actions[i]=board_move(env.obs[i],np.flatnonzero(env.mask[i]),rng[i])
            env.step(actions)
            for i in np.flatnonzero(active&env.done.astype(bool)):
                f,s,hs,ph=subset[i];reward=env.reward[i]
                score=.5 if reward==0 else float((reward>0)==(before[i]==seats[i]))
                rows.append(dict(familiar=f,seed=s,held_seat=hs,plays_haven=ph,score=score,steps=step+1))
                active[i]=False
        assert not active.any()
    summary={}
    for ph in (False,True):
        cluster=np.zeros((7,trials))
        for f in range(7):
            for t in range(trials):
                scores=[r["score"] for r in rows if r["familiar"]==f and r["plays_haven"]==ph and r["seed"]==9272611+10007*t+f]
                assert len(scores)==2;cluster[f,t]=np.mean(scores)
        rng=np.random.default_rng(914);bs=[np.take_along_axis(cluster,rng.integers(0,trials,size=cluster.shape),axis=1).mean() for _ in range(2000)]
        summary["play_heldout" if ph else "opp_heldout"]=dict(score=cluster.mean(),games=14*trials,deck_stratified_paired_95=np.quantile(bs,[.025,.975]).tolist())
    atomic_json(out,dict(checkpoint_sha=sha(checkpoint),update=update,opponent="board",trials=trials,source=source,summary=summary,cases=rows))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--checkpoint",type=Path)
    p.add_argument("--trials",type=int,default=6);a=p.parse_args()
    if a.checkpoint:evaluate(a.checkpoint,a.out,a.trials)
    else:qualify(a.out)
