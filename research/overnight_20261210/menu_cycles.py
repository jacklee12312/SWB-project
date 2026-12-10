"""Diagnose the original 2,000-command draws under unchanged legal masks and deployed policies."""
import argparse
from collections import Counter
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


def physical(game):
    # Offline diagnostic taken only after a policy decision is fixed.
    fp=json.loads(game.fingerprint())
    return {k:hashlib.sha256(json.dumps(v,sort_keys=True,separators=(",",":")).encode()).hexdigest()
            for k,v in dict(players=fp["state"]["players"],rng=fp["rng_state"],state=fp["state"],internals=fp["internals"]).items()}


def semantic(desc):
    option=desc.get("option") or {}
    action=desc["type"]
    if "option_id" in option:
        action+="/"+str(option["option_id"]).split(":")[0]
        if "fusion" in str(option["option_id"]):action+="/"+str(option["option_id"]).split(":")[1]
    return action


def run(archive,checkpoint,out):
    torch.set_num_threads(2);core=load_engine();root=core_root();decks=json.loads((root/"data/decks/fixtures.json").read_bytes())
    bundle=json.loads((root/"data/bundle.json").read_bytes())
    model,_=load_weights(checkpoint,card_features(bundle),"cpu")
    old=json.loads(archive.read_bytes());assert old["checkpoint_sha256"]==sha(checkpoint) and old["opponent"]=="board"
    capped=[r for r in old["cases"] if r["steps"]==2000];rows=[]
    for r in capped:
        g=normal(core,decks,r["deck_a"],r["deck_b"],r["seed"])
        rng=np.random.default_rng(r["seed"]+9301)
        cache={};counts=Counter();words=[];seen={};audit={};evidence=[];same=0
        for t in range(2000):
            actor=g.decision_player;view=g.observation_v6();mask=g.mask();legal=g.legal_actions()
            obs=np.frombuffer(view,np.uint8)
            key=(actor,view,mask)
            if actor==r["agent_seat"]:
                model_key=(view[:observation_width(model)],mask)
                if model_key not in cache:
                    with torch.inference_mode():
                        logits,_=model(torch.from_numpy(np.frombuffer(model_key[0],np.uint8).copy())[None])
                        cache[model_key]=max(legal,key=lambda a:float(logits[0,a]))
                move=cache[model_key]
            else:move=board_move(obs,legal,rng)
            word=semantic(json.loads(core.describe_action(g,move)))
            words.append(word);counts[(actor,word)]+=1
            if key in seen:
                same+=1
                prev=seen[key]
                if t-prev<=24 and len(evidence)<2:
                    if key not in audit:audit[key]=(physical(g),t)
                    else:
                        prev_fp,past=audit[key];now=physical(g)
                        if past!=t and all(q["cycle_words"]!=words[prev:t] for q in evidence):
                            evidence.append(dict(seat=actor,at=t,turn=int(obs[0]),cycle_length=t-prev,cycle_words=words[prev:t],
                                move=move,legal=legal,exact_view_and_mask=True,view_sha=hashlib.sha256(view).hexdigest(),
                                fingerprints_equal={k:v==now[k] for k,v in prev_fp.items()}))
            seen[key]=t
            reward,done,cut=g.step(move)
            if done or cut:
                score=.5 if reward==0 else float((reward>0)==(actor==r["agent_seat"]))
                break
        rows.append(dict(deck_a=r["deck_a"],deck_b=r["deck_b"],seed=r["seed"],agent_seat=r["agent_seat"],
            replay_steps=t+1,replay_score=score,replay_truncated=bool(cut),match_archived_result=t+1==r["steps"] and score==r["score"],
            full_view_revisits=same,distinct_model_views=len(cache),counts=[dict(seat=s,action=a,n=n) for (s,a),n in counts.most_common()],
            repeated_examples=evidence,tail=words[-12:]))
    atomic_json(out,dict(original_archive=archive.name,archive_sha=sha(archive),checkpoint_sha=sha(checkpoint),binding=sha(root/"python/swb_core.pyd"),
        archived_games=len(old["cases"]),archived_capped=len(capped),cases=rows,
        scope="Replays every 2,000-command game in the already frozen greedy Small 10M versus board arena, using both policies and the same chance and board tie streams. Exact repeated full views include all 2,988 bytes plus legal masks. Physical/RNG fingerprints are offline evidence only. The four selected games represent long draws, not prevalence in ordinary self-play."))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("archive","checkpoint","out"):p.add_argument("--"+key,required=True,type=Path)
    args=p.parse_args();run(args.archive,args.checkpoint,args.out)
