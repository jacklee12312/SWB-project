"""Stress the closed two-deck belief model on additional legal Portalcraft decks made of mixed lists."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from archetype_samples import capture
from archetype_belief import complete,empirical_loss,fit,hand_rates,paired_ci
from runtime import core_root,load_engine,sha
from scripted import board_move
from train import atomic_json


def hybrid(a,b,quarter,rng,divisions=4):
    if quarter==0:return list(a)
    if quarter==divisions:return list(b)
    x,y=Counter(a),Counter(b)
    common=x&y
    l=list((x-common).elements());r=list((y-common).elements());m=len(l)
    assert len(r)==m and not set(l).intersection(r)
    n=int(np.floor(m*quarter/divisions+.5))
    cards=list(common.elements())+rng.choice(l,m-n,replace=False).tolist()+rng.choice(r,n,replace=False).tolist()
    assert len(cards)==40 and max(Counter(cards).values())<=3
    return rng.permutation(cards).tolist()


def generate(policy,trials,out,novel=False):
    root=core_root();core=load_engine()
    ds=json.loads((root/"data/decks/fixtures.json").read_bytes())
    a,b=(ds[k]["card_ids"] for k in (3,4));ids=sorted(set(a)^set(b))
    levels=(0,1,3,5,7,8) if novel else (0,1,2,3,4)
    divisions=8 if novel else 4
    records=[];layouts=set();groups=0
    for roll in range(trials):
        for own in range(7):
            for seat in (0,1):
                group=14*roll+own*2+seat;seed=(98415301 if novel else 95270191)+group*101;start=None;groups+=1
                for idx,level in enumerate(levels):
                    mixed=hybrid(a,b,level,np.random.default_rng((819761 if novel else 431711)+group),divisions)
                    if 0<level<divisions:layouts.add(tuple(sorted(mixed)))
                    p,q=ds[own],dict(card_ids=mixed,class_id=7)
                    if seat==1:p,q=q,p
                    g=core.Game(p["card_ids"],p["class_id"],q["card_ids"],q["class_id"],seed);g.set_pov_recording(True);g.reset(seed)
                    opening=(g.observation_v6(seat),g.player_information(seat))
                    if start is None:start=opening
                    else:assert opening==start
                    rng=np.random.default_rng(seed+121767);recorded=set()
                    for _ in range(500):
                        ob=np.frombuffer(g.observation_v6(),np.uint8);legal=g.legal_actions()
                        if g.decision_player==seat:
                            stage=int(ob[22])
                            if stage>4:break
                            if 1<=stage<=4 and stage not in recorded and len(legal)>1:
                                audit=json.loads(g.player_information(seat))
                                if audit["active_player"]==seat and audit["pending"] is None:
                                    records.append(capture(g,seat,stage,ids,roll,idx,seat,group,0 if policy=="uniform" else 1))
                                    recorded.add(stage)
                                    if stage==4:break
                        move=int(rng.choice(legal)) if policy=="uniform" else board_move(ob,legal,rng)
                        _,done,cut=g.step(move)
                        if done or cut:break
    packed={k:np.stack([r[k] for r in records]) for k in ("board","known","grave","played","nums","stage","deck","group","hand")}
    common=Counter(a)&Counter(b);m=40-sum(common.values())
    np.savez_compressed(out,**packed,signature_ids=np.asarray(ids),exclusive_to=np.asarray([int(i in b) for i in ids]),
        n_common=sum(common.values()),swappable=m,fraction_b=np.array([int(np.floor(m*k/divisions+.5))/m for k in levels]),
        matched_openings=groups,unique_hybrid_lists=len(layouts),policy=policy,binding=sha(root/"python/swb_core.pyd"))


def features(ds):
    return np.column_stack([ds["board"],ds["known"],ds["grave"],ds["nums"][:,[0,1,2,3,4,5,6,8]],ds["played"]])


def evaluate(out):
    raw=out.parent;trial={}
    for b in ("uniform","board"):
        source=raw/f"archetype-{b}.npz";may=raw/f"archetype-shift-{b}.npz"
        with np.load(source) as f:old={k:f[k] for k in f}
        with np.load(may) as f:new={k:f[k] for k in f}
        use=(old["roll"]%4!=3)&complete(old)
        pred=fit(features(old)[use],old["deck"][use])(features(new))
        rate=hand_rates(old,use);bucket=(new["nums"][:,3].astype(int)//2).clip(0,4)
        stage=new["stage"];group=new["group"];truth=new["hand"].astype(float);unknown=new["known"]==0
        left=rate[0,stage,bucket];right=rate[1,stage,bucket]
        both=((new["played"][:,new["exclusive_to"]==0].sum(1)>0)&(new["played"][:,new["exclusive_to"]==1].sum(1)>0))
        results=[]
        for k in range(5):
            rows=new["deck"]==k;frac=float(new["fraction_b"][k])
            mask=rows[:,None]&unknown
            def mix(p):
                return empirical_loss(((1-p)*left+p*right)[mask],truth[mask])
            flat=mix(.5);inferred=mix(pred[:,None]);fraction_based=mix(frac)
            group_ids=np.broadcast_to(group[:,None],mask.shape)[mask]
            confidence=(pred>=.9)|(pred<=.1)
            results.append(dict(index=k,fraction_from_b_among_differences=frac,n_observations=int(rows.sum()),
                tested_uncertain_hand_labels=int(mask.sum()),average_binary_deck_probability=float(pred[rows].mean()),
                confident=int(np.sum(confidence&rows)),both_deck_signatures_played=int(np.sum(both&rows)),
                high_confidence_despite_both=int(np.sum(confidence&both&rows)),uncertain_hand_loss_equal=float(flat.mean()),
                uncertain_hand_loss_public_fit=float(inferred.mean()),hand_loss_difference_95=paired_ci(inferred-flat,group_ids),
                hand_loss_oracle_fraction_diagnostic=float(fraction_based.mean())))
        trial[b]=dict(games=5*int(new["matched_openings"]),matched_five_way_openings=int(new["matched_openings"]),
            distinct_hybrid_deck_multisets=int(new["unique_hybrid_lists"]),common_copy_count=int(new["n_common"]),
            swappable_copy_count=int(new["swappable"]),source=may.name,source_sha=sha(may),results=results)
    atomic_json(out,dict(trials=trial,scope="Each hybrid is one real 40-card deck validated by the native Game constructor, with no more than three copies. A continuous composition fraction is not the probability that the deck belongs to pure class B. Every hand target uses its actual hidden identity only as a supervised score. Logged proper-score differences are assessed on entirely new seeds with within-game clustering."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--policy",choices=["uniform","board"]);p.add_argument("--trials",type=int,default=24);p.add_argument("--out",type=Path,required=True)
    p.add_argument('--novel',action='store_true')
    args=p.parse_args();torch.set_num_threads(2)
    if args.policy:generate(args.policy,args.trials,args.out,args.novel)
    else:evaluate(args.out)
