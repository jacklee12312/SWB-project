"""Generate paired, native tactic continuations. Hidden W/L labels never enter the policy observations."""
import argparse
import json
from pathlib import Path
import numpy as np
from artifact_stages import ALPHA,BETA,GAMMA,OMEGA,STRIKER,ANALYTIC,start,fuse,hand_ids,pick
from runtime import load_engine,sha
from train import atomic_json

FILL=(10002120,10001110,10403120,10574120,10772110,10874120,10872120)


def one(core,seed):
    rng=np.random.default_rng(seed)
    spare=int(rng.choice([BETA,GAMMA]))
    hand=[ALPHA,ALPHA,BETA,GAMMA,spare,STRIKER,ANALYTIC]
    hand+=list(map(int,rng.choice(FILL,size=int(rng.integers(0,3)),replace=False)))
    rng.shuffle(hand)
    hp=int(rng.integers(1,11));steps=2*int(rng.integers(17,25))
    rows=[];hashes=[];choices=[];targets=[];ends=[]
    for ordered in ((BETA,GAMMA),(GAMMA,BETA)):
        g=start(core,hand,opponent_hp=hp)
        for idx,material in enumerate(ordered):
            source=[i for i,c in enumerate(hand_ids(g)) if c==ALPHA][idx]
            fuse(core,g,source,[material])
        opener=lambda d:d["type"]=="begin_fusion" and d["card"]==STRIKER
        cancel=lambda d:(d.get("option") or {}).get("option_id")=="fusion:cancel"
        a=pick(core,g,opener);g.step(a);c=pick(core,g,cancel);g.step(c)
        for _ in range((steps-2)//2):
            assert g.mask()[a];g.step(a);assert g.mask()[c];g.step(c)
        g.step(0);g.step(0)
        obs=g.observation_v7(0);assert obs[:2988]==g.observation_v6(0)
        rows.append(np.frombuffer(obs,np.uint8));hashes.append(g.mask())
        slots=[i for i,c in enumerate(hand_ids(g)) if c==ALPHA]
        labels=[];acts=[]
        for slot in slots:
            child=g.clone_game();path=fuse(core,child,slot,[spare])
            acts.append(path[0]);final_hand=hand_ids(child)
            form=OMEGA if OMEGA in final_hand else ALPHA
            assert final_hand.count(ALPHA)==(2 if form==ALPHA else 1)
            if form==ALPHA:
                child.step(0);assert not child.terminated
                labels.append(0)
            else:
                assert form==OMEGA
                child.step(pick(core,child,lambda d:d["type"]=="play" and d["card"]==OMEGA))
                child.step(pick(core,child,lambda d:d["type"]=="attack" and d["attacker"]==OMEGA and d["target"]["zone"]=="leader"))
                assert child.terminated and child.winner==0;labels.append(1)
        assert sum(labels)==1
        targets.append(labels.index(1));choices.append(acts);ends.append(labels)
    assert np.array_equal(rows[0][:2988],rows[1][:2988]) and not np.array_equal(*rows)
    assert hashes[0]==hashes[1] and choices[0]==choices[1] and targets[0]!=targets[1]
    return rows,choices,targets,dict(seed=seed,hand=hand,spare=spare,opponent_hp=hp,common_menu_commands=steps,plans=choices[0],outcomes=ends)


def generate(out,seed,pairs):
    engine=load_engine();xs=[];actions=[];labels=[];cases=[]
    for i in range(pairs):
        result=one(engine,seed+i)
        x,a,y,r=result;xs.extend(x);actions.extend(a);labels.extend(y);cases.append(r)
        if (i+1)%32==0:print(i+1,"native pairs",flush=True)
    np.savez_compressed(out,obs=np.array(xs),actions=np.array(actions),labels=np.array(labels),seed=seed)
    atomic_json(out.with_suffix(".json"),dict(binding=sha(engine.__file__),pairs=pairs,native_branches=4*pairs,
        packed_length=xs[0].size,identical_old_observation_pairs=pairs,opposite_winning_plan_pairs=pairs,
        cases=cases,file_sha=sha(out),scope="Imported paired scenarios with randomized slot permutations, reserve identity, filler mix, enemy health and history flush length. Each plan is fully executed on the native engine through Omega lethal or a failed-form end-turn fallback."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--seed",type=int,required=True);p.add_argument("--pairs",type=int,required=True)
    a=p.parse_args();generate(a.out,a.seed,a.pairs)
