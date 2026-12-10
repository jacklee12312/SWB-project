"""Evaluate all terminal replies for two hidden worlds and certify a single observable continuation policy."""
import argparse
from collections import Counter
import json
from pathlib import Path

from runtime import load_engine
from train import atomic_json

STEALTH=10511110
WARD=10001130
BANISH=10701310
SWEEP=10361310
FILLER=10002120


def position(core,hidden,seed):
    spec=dict(seed=seed,turn=7,
              me=dict(class_id=1,hp=10,pp=4,max_pp=4,evo=0,super_evo=0,turns_started=4,
                      hand=[STEALTH,WARD],deck=[FILLER]),
              opp=dict(class_id=6,hp=1,pp=3,max_pp=3,evo=0,super_evo=0,turns_started=3,
                       hand=[hidden],deck=[FILLER]*3))
    g=core.scenario(json.dumps(spec));g.set_pov_recording(True)
    return g,spec


def continuation(legal):
    # Acting player zero's policy after its root move. The legal candidate list alone is sufficient here.
    face=[a for a in legal if 10<=a<40 and (a-10)%6==0]
    if face:return face[0]
    return 0 if 0 in legal else min(legal)


def solve(g,policy,count,depth=0):
    count["nodes"]+=1;count["max_depth"]=max(count["max_depth"],depth)
    if g.terminated:
        count["terminals"]+=1
        assert g.winner in (0,1)
        return float(g.winner==0),[]
    if depth>36 or count["nodes"]>50000:raise RuntimeError("Terminal certificate exceeded its bound")
    actor=g.decision_player;all_actions=list(g.legal_actions())
    permitted=[continuation(all_actions)] if actor==0 and policy=="visible" else all_actions
    branches=[]
    for action in permitted:
        child=g.clone_game();child.step(action)
        v,line=solve(child,policy,count,depth+1);branches.append((v,[int(action),*line]))
    return (max if actor==0 else min)(branches,key=lambda item:item[0])


def run(out):
    core=load_engine();results={};views=[];owner=[]
    for kind,hidden in (("targeted_banish",BANISH),("area_damage",SWEEP)):
        g,spec=position(core,hidden,114739)
        assert g.decision_player==0
        views.append((g.player_information(0),g.observation_v6(0),g.mask()))
        owner.append(g.player_information(1))
        root_actions={}
        for a in g.legal_actions():
            child=g.clone_game();child.step(a)
            info=json.loads(core.describe_action(g,a))
            records={}
            for policy in ("oracle","visible"):
                counts=Counter()
                v,line=solve(child,policy,counts)
                # Replay the adversarial response and check the actual terminal outcome.
                check=g.clone_game()
                for action in [a,*line]:
                    assert check.mask()[action];check.step(action)
                assert check.terminated and float(check.winner==0)==v
                records[policy]=dict(win=v,line=[int(a),*line],**counts)
            root_actions[str(a)]=dict(description=info,policies=records)
        results[kind]=dict(spec=spec,actions=root_actions)
    assert views[0]==views[1] and owner[0]!=owner[1]
    outcomes={int(a):[r["actions"][a]["policies"]["oracle"]["win"] for r in results.values()]
              for a in results["targeted_banish"]["actions"]}
    for r in results.values():
        assert all(a["policies"]["oracle"]["win"]==a["policies"]["visible"]["win"] for a in r["actions"].values())
    assert outcomes=={0:[0.,0.],1:[1.,0.],2:[0.,1.]},outcomes
    priors=[]
    for probability in (0.,.2,.5,.8,1.):
        ev={a:probability*r[0]+(1-probability)*r[1] for a,r in outcomes.items()}
        optimum=max(ev.values())
        priors.append(dict(prior_targeted_banish=probability,win_by_action=ev,optimal_actions=[a for a,v in ev.items() if v==optimum],
                           attainable_win=optimum,clairvoyant_win=1.,value_of_perfect_information=1.-optimum))
    atomic_json(out,dict(equal_full_view_encoding_mask=True,owner_positive=True,
        payoffs=outcomes,priors=priors,worlds=results,
        scope="Imported endgames with a stipulated two-card prior, from first choice to actual terminal winner. A single continuation using legal face attacks or passing attains every perfect-state upper bound against all opponent replies. No hidden card identity or world selection enters that continuation."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();run(a.out)
