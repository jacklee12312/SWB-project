"""Compute the deployed policy's exact geometric waiting law on witnessed fusion/cancel cycles."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from evaluate import load_weights,observation_width
from menu_cycles import physical
from model import card_features
from natural_tactics import normal
from runtime import core_root,load_engine,sha
from scripted import board_move
from train import atomic_json


def logits(net,game):
    view=game.observation_v6()
    with torch.inference_mode():
        scores,_=net(torch.from_numpy(np.frombuffer(view[:observation_width(net)],np.uint8).copy())[None])
    return {a:float(scores[0,a]) for a in game.legal_actions()}


def logprob(scores,action,temp):
    others=[(v-scores[action])/temp for k,v in scores.items() if k!=action]
    if not others:return 0.,-math.inf
    logodds=float(np.logaddexp.reduce(others))
    return -float(np.logaddexp(0.,logodds)),-float(np.logaddexp(0.,-logodds))


def locate(core,decks,case,net):
    g=normal(core,decks,case["deck_a"],case["deck_b"],case["seed"]);rng=np.random.default_rng(case["seed"]+9301)
    wanted=case["repeated_examples"][0]
    for _ in range(wanted["at"]):
        if g.decision_player==case["agent_seat"]:
            values=logits(net,g);a=max(values,key=values.get)
        else:a=board_move(np.frombuffer(g.observation_v6(),np.uint8),g.legal_actions(),rng)
        g.step(a)
    import hashlib
    assert hashlib.sha256(g.observation_v6()).hexdigest()==wanted["view_sha"] and g.mask()[wanted["move"]]
    return g,wanted["move"]


def run(diagnosis,checkpoints,out):
    torch.set_num_threads(2);core=load_engine();root=core_root()
    decks=json.loads((root/"data/decks/fixtures.json").read_bytes());printed=card_features(json.loads((root/"data/bundle.json").read_bytes()))
    source=json.loads(diagnosis.read_bytes());assert source["binding"]==sha(root/"python/swb_core.pyd")
    nets={k:load_weights(p,printed,"cpu")[0] for k,p in checkpoints};results=[]
    for case in source["cases"]:
        game,begin=locate(core,decks,case,nets["10m"])
        menu=game.clone_game();menu.step(begin)
        cancel,=[a for a in menu.legal_actions() if (json.loads(core.describe_action(menu,a)).get("option") or {}).get("option_id")=="fusion:cancel"]
        back=menu.clone_game();back.step(cancel)
        assert game.observation_v6()==back.observation_v6() and game.mask()==back.mask()
        before,after=physical(game),physical(back)
        assert before["players"]==after["players"] and before["rng"]==after["rng"]
        t=case["repeated_examples"][0]["at"];records={}
        for label,net in nets.items():
            a=logits(net,game);b=logits(net,menu);part={}
            for temp in (.5,1.,1.5):
                lp,lpa=logprob(a,begin,temp);lq,lqa=logprob(b,cancel,temp)
                log_exit=float(np.logaddexp(lpa,lp+lqa));log_loop=lp+lq
                k=(2000-t)//2
                part[str(temp)]=dict(choose_begin=math.exp(lp),conditional_cancel=math.exp(lq),exit_probability=math.exp(log_exit),
                    expected_completed_loops=math.expm1(-log_exit),after_32_pairs=math.exp(32*log_loop),
                    probability_all_full_pairs_to_step_cap=math.exp(k*log_loop),
                    conditional_leave_at_root=math.exp(lpa-log_exit),conditional_leave_in_menu=math.exp(lp+lqa-log_exit))
                assert abs(part[str(temp)]["conditional_leave_at_root"]+part[str(temp)]["conditional_leave_in_menu"]-1)<1e-9
            ag=np.array(list(a));bg=np.array(list(b));ap=np.exp(np.array([logprob(a,int(i),1.)[0] for i in ag]));bp=np.exp(np.array([logprob(b,int(i),1.)[0] for i in bg]))
            rng=np.random.default_rng(case["seed"]+7133);survive=0
            for roll in range(64):
                g=game.clone_game()
                for ix in range(32):
                    action=int(rng.choice(ag,p=ap));g.step(action)
                    if action!=begin:break
                    assert g.observation_v6()==menu.observation_v6() and g.mask()==menu.mask()
                    action=int(rng.choice(bg,p=bp));g.step(action)
                    if action!=cancel:break
                    assert g.observation_v6()==game.observation_v6() and g.mask()==game.mask()
                else:survive+=1
            records[label]=dict(greedy_repeats=max(a,key=a.get)==begin and max(b,key=b.get)==cancel,
                actual_native_survivors_32_pairs=survive,trials=64,temperatures=part)
        results.append(dict(seed=case["seed"],at=t,begin=begin,cancel=cancel,legal_root=game.legal_actions(),legal_menu=menu.legal_actions(),policies=records))
    atomic_json(out,dict(cases=results,binding=source["binding"],diagnosis_sha=sha(diagnosis),
        checkpoints={k:sha(p) for k,p in checkpoints},scope="Conditional on reaching one of four exact repeating main views found in the earlier capped 10M games. Two observations and both raw masks repeat, players and chance RNG are unchanged. With independently sampled actions, loop mass is p(begin)*q(cancel|begin), expected completed loops before another action is l/(1-l), and k consecutive returns have probability l^k. The first exit need not be a win or a different turn. Log-domain complements avoid loss of very small escape probabilities. The reported probabilities are conditional, not a population rate or training-distribution prior."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--diagnosis",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--checkpoint",action="append",nargs=2,required=True)
    a=p.parse_args();run(a.diagnosis,[(k,Path(v)) for k,v in a.checkpoint],a.out)
