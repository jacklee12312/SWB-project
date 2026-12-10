"""Measure the frequency of public leader protection in independently sampled ordinary matches."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from evaluate import load_weights,observation_width
from model import card_features
from runtime import Matches,core_root,sha
from train import atomic_json


def run(out,trials,checkpoint,dragon_only,affected_only=False,samples=None):
    torch.set_num_threads(2)
    bundle=json.loads((core_root()/"data/bundle.json").read_bytes())
    index=next(i+1 for i,c in enumerate(bundle["cards"]) if c["card_id"]==10444120)
    decks=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
    pairs=[(a,b) for a in range(7) for b in range(7) if not dragon_only or any(decks[k]["class_id"]==4 for k in (a,b))]
    assert len(pairs)==(13 if dragon_only else 49)
    if affected_only:
        sources={10444120,10474120}
        affected={i for i,d in enumerate(decks) if sources.intersection(d["card_ids"])}
        pairs=[(a,b) for a,b in pairs if a in affected or b in affected]
        assert len(pairs)==24
    model=None
    if checkpoint:
        model,_=load_weights(checkpoint,card_features(bundle),"cpu")
        width=observation_width(model)
    game_rows=[]
    sample_rows=[]
    for trial in range(trials):
        seed_base=40873007 if affected_only else 30972169
        seeds=[seed_base+10007*trial+307*(7*a+b) for a,b in pairs]
        choices=[np.random.default_rng(s+3193) for s in seeds]
        game=Matches(73,len(pairs),3,pairs=pairs,seeds=seeds,observation_version=6)
        active=np.ones(len(pairs),bool)
        totals=[Counter() for _ in pairs]
        for _ in range(2000):
            ids=np.flatnonzero(active)
            if not len(ids):
                break
            ob=game.obs[ids]
            mask=game.mask[ids].astype(bool)
            with torch.inference_mode():
                if model:
                    logits,_=model(torch.from_numpy(ob[:,:width].copy()))
                    probs=logits.masked_fill(~torch.from_numpy(mask),-torch.inf).softmax(-1).numpy()
                else:
                    probs=mask.astype(float)
            actions=game.mask.argmax(1).astype(np.int64)
            opposite=ob[:,2972:2988]
            protected=opposite[:,[3,6,9,12,15]].any(axis=1)
            assert not opposite[:,0].any()
            additive=opposite[:,1].astype(np.int32)+256*opposite[:,2].astype(np.int32)
            additive=np.where(additive>=32768,additive-65536,additive)
            history=ob[:,1408:1792].reshape(-1,32,12)[:,:24]
            card=history[...,4].astype(int)+256*history[...,5].astype(int)
            played=(history[...,0]==4)&(history[...,1]==1)&(card==index)
            recent=(played&((history[...,2].astype(int)+1)>=ob[:,0,None])).any(axis=1)
            face=mask[:,10:40:6].any(axis=1)
            for k,i in enumerate(ids):
                dist=probs[k];actions[i]=choices[i].choice(112,p=dist/dist.sum(dtype=float))
                if samples is not None and face[k] and (protected[k] or additive[k]>0):
                    sample_rows.append((ob[k].copy(),mask[k].copy(),seeds[i],bool(protected[k]),int(additive[k])))
                t=totals[i];t["decisions"]+=1
                t["opponent_dragon_decisions"]+=int(decks[pairs[i][1-game.seat[i]]]["class_id"]==4)
                t["multi_action"]+=int(mask[k].sum()>1)
                t["forced_end_turn"]+=int(mask[k].sum()==1 and actions[i]==0)
                t["opponent_additive_positive"]+=int(additive[k]>0)
                t["opponent_additive_stacked"]+=int(additive[k]>1)
                t["additive_face_legal"]+=int(additive[k]>0 and face[k])
                t["face_legal"]+=int(face[k])
                t["opponent_protected"]+=int(protected[k])
                t["protected_face_legal"]+=int(protected[k] and face[k])
                t["face_selected_into_protection"]+=int(protected[k] and actions[i] in (10,16,22,28,34))
                capped=ob[k,819]==1
                t["opponent_maxhp_one"]+=int(capped)
                for name,guess in (("maxhp_one",capped),("maxhp_one_and_recent_zoe",capped and recent[k])):
                    if guess or protected[k]:
                        label="tp" if guess and protected[k] else "fp" if guess else "fn"
                        t[name+"_"+label]+=1
            game.step(actions)
            for i in np.flatnonzero(active&game.done.astype(bool)):
                game_rows.append(dict(pair=pairs[i],seed=seeds[i],counts=dict(totals[i])))
                active[i]=False
        assert not active.any()
    total=Counter()
    for g in game_rows:
        total.update(g["counts"])
    if samples is not None:
        if not sample_rows:
            raise ValueError("No eligible face attack with an observed modifier")
        x,m,seeds,immune,additive=zip(*sample_rows)
        np.savez_compressed(samples,obs=np.stack(x),mask=np.stack(m),seeds=seeds,immune=immune,additive=additive)
    atomic_json(out,dict(policy="sampled frozen PPO" if model else "uniform legal",checkpoint=sha(checkpoint) if checkpoint else None,
                         coverage="matchups containing either printed damage-modifier source" if affected_only else ("only matchups containing Dragon" if dragon_only else "all seven decks equally weighted in ordered pairs"),
                         games=len(game_rows),games_with_protection=sum(r["counts"]["opponent_protected"]>0 for r in game_rows),
                         totals=dict(total),by_game=game_rows,
                         scope="Face attacks into protection may trigger other useful effects. Counts are opportunities, not estimates of policy regret."))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--trials",type=int,default=8)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--dragon-only",action="store_true")
    p.add_argument("--affected-decks",action="store_true")
    p.add_argument("--samples",type=Path)
    args=p.parse_args()
    run(args.out,args.trials,args.checkpoint,args.dragon_only,args.affected_decks,args.samples)
