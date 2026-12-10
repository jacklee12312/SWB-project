"""Matched-seat policy evaluations against legal undisclosed mixtures of the two Portalcraft decks."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from archetype_shift import hybrid
from evaluate import load_weights,observation_width
from model import card_features
from runtime import core_root,load_engine,Matches,sha
from scripted import board_move
from train import atomic_json


def schedule(decks,repeats,seed):
    layouts=[];jobs=[];a,b=[decks[k]["card_ids"] for k in (3,4)]
    for roll in range(repeats):
        for own in range(len(decks)):
            group=roll*len(decks)+own
            for level in (0,1,3,5,7,8):
                deck=hybrid(a,b,level,np.random.default_rng(seed+group*109),8)
                index=len(decks)+len(layouts)
                layouts.append(dict(name="Portal mixture",card_ids=deck,class_id=7))
                for seat in (0,1):
                    pair=(own,index) if seat==0 else (index,own)
                    jobs.append(dict(pair=pair,own=own,level=level,roll=roll,seat=seat,chance=seed+17+group*9973,
                        composition_sha=hashlib.sha256(np.asarray(sorted(deck),dtype="<i8").tobytes()).hexdigest()))
    return decks+layouts,jobs


def confidence(rows,score):
    # A common chance seed spans every mixture and both observer seats. Resample whole opportunities.
    groups={}
    for r,s in zip(rows,score):
        groups.setdefault((r["own"],r["roll"]),[]).append(s)
    means={k:np.mean(v) for k,v in groups.items()}
    rng=np.random.default_rng(861127);tot=np.zeros(2000)
    for own in range(7):
        matches=np.array([v for (i,_),v in means.items() if i==own]);tot+=rng.choice(matches,(len(tot),len(matches))).mean(1)/7
    return np.quantile(tot,[.025,.975]).tolist()


def subsets(rows):
    return {"pure":[r for r in rows if r["level"] in (0,8)],"novel":[r for r in rows if r["level"] not in (0,8)],
            **{f"level_{k}":[r for r in rows if r["level"]==k] for k in (0,1,3,5,7,8)}}


def run(checkpoint,out,repeats,seed,batch,reference):
    root=core_root();core=load_engine();torch.set_num_threads(2)
    ds=json.loads((root/"data/decks/fixtures.json").read_bytes())
    decks,jobs=schedule(ds,repeats,seed)
    printed=card_features(json.loads((root/"data/bundle.json").read_bytes()))
    model,upd=load_weights(checkpoint,printed,"cpu");rows=[];start=time.monotonic()
    for offset in range(0,len(jobs),batch):
        group=jobs[offset:offset+batch];n=len(group);target=np.asarray([j["seat"] for j in group])
        e=Matches(seed,n,2,pairs=[j["pair"] for j in group],seeds=[j["chance"] for j in group],deck_definitions=decks,observation_version=6)
        active=np.ones(n,bool)
        rng=[np.random.default_rng(j["chance"]+9107) for j in group]
        for step in range(1,2001):
            if not active.any():break
            whose=e.seat.copy()
            a=e.mask.argmax(1).astype(np.int64)
            ids=np.flatnonzero(active&(whose==target))
            if ids.size:
                with torch.inference_mode():
                    logits,_=model(torch.from_numpy(e.obs[ids,:observation_width(model)]))
                    a[ids]=logits.masked_fill(~torch.from_numpy(e.mask[ids]).bool(),-1e9).argmax(1).numpy()
            for i in np.flatnonzero(active&(whose!=target)):
                a[i]=board_move(e.obs[i],np.flatnonzero(e.mask[i]),rng[i])
            e.step(a)
            for i in np.flatnonzero(active&e.done.astype(bool)):
                score=.5 if e.reward[i]==0 else float((e.reward[i]>0)==(whose[i]==target[i]))
                rows.append({k:v for k,v in group[i].items() if k!="pair"}|dict(score=score,decisions=step))
                active[i]=False
        if active.any():raise RuntimeError("arena exceeded game horizon")
    rows.sort(key=lambda r:(r["roll"],r["own"],r["level"],r["seat"]));assert len(rows)==len(jobs)
    summary={}
    old=None
    if reference:
        parent=json.loads(reference.read_bytes())
        assert parent["binding"]==sha(root/"python/swb_core.pyd") and parent["board_source"]==sha(Path(__file__).with_name("scripted.py"))
        key=lambda r:(r["roll"],r["own"],r["level"],r["seat"],r["chance"],r["composition_sha"])
        old={key(r):r["score"] for r in parent["cases"]}
        assert len(old)==len(rows) and all(key(r) in old for r in rows)
    for name,items in subsets(rows).items():
        scores=np.array([r["score"] for r in items]);counts=Counter(scores)
        entry=dict(games=len(items),wins=counts[1],draws=counts[.5],losses=counts[0],score=float(scores.mean()),paired_95=confidence(items,scores))
        if old:
            delta=scores-[old[key(r)] for r in items]
            entry.update(delta_vs_reference=float(delta.mean()),delta_95=confidence(items,delta))
        summary[name]=entry
    atomic_json(out,dict(summary=summary,cases=rows,checkpoint=str(checkpoint),checkpoint_sha=sha(checkpoint),update=upd,
        board_source=sha(Path(__file__).with_name("scripted.py")),reference=str(reference) if reference else None,
        binding=sha(root/"python/swb_core.pyd"),seed=seed,seconds=time.monotonic()-start,
        scope="Seven fixed agent decks. Opponent uses the same frozen board heuristic with a real Lishenna/Miu hybrid deck. Chance and mixed compositions shared across policy checkpoints and seats. The tested policy sees its own cards, the opponent class and its genuine observer view, never the mixture or opponent hand. Bootstrap resamples chance/composition blocks within agent deck, retaining both seats and ratios. Four unseen interior ratios are pooled separately from the two originals; only one training trajectory per checkpoint."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--repeats",type=int,default=4);p.add_argument("--seed",type=int,default=68104279)
    p.add_argument("--batch",type=int,default=48);p.add_argument("--reference",type=Path)
    a=p.parse_args();run(a.checkpoint,a.out,a.repeats,a.seed,a.batch,a.reference)
