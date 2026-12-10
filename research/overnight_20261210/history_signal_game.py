"""A public attack-order signal in four real terminal subgames, with indistinguishable current boards."""
import argparse
from collections import Counter
import json
from pathlib import Path

from belief_endgame import BANISH,SWEEP,STEALTH,continuation
from runtime import load_engine
from train import atomic_json

BIG=10002120
SLOW=10104120
LEFT=10201110
RIGHT=10501110


def position(core,hidden,reverse,*,matching=False,trace_out=None):
    spec=dict(seed=642103,turn=7,
        me=dict(class_id=1,hp=10,turns_started=4,max_pp=6,pp=0,hand=[STEALTH,BIG],deck=[SLOW,SLOW]),
        opp=dict(class_id=6,hp=1,turns_started=3,max_pp=3,pp=3,hand=[hidden],deck=[SLOW]*3,
                 board=[dict(card=id,atk=1,hp=1,can_attack=True) for id in (LEFT,LEFT if matching else RIGHT)]))
    g=core.scenario(json.dumps(spec));g.set_pov_recording(True)
    if trace_out is not None:
        from perspective_trace import PerspectiveTrace
        trace=PerspectiveTrace(g);step=trace.step
    else:step=g.step
    step(0)
    assert g.decision_player==1
    prefix=[16,10] if reverse else [10,16]
    for a in [*prefix,0]:
        assert g.mask()[a]
        step(a)
    assert g.decision_player==0
    if trace_out is not None:trace_out.extend(trace.history(0))
    return g,spec


def solve(g,fixed,count,depth=0):
    count["nodes"]+=1;count["max_depth"]=max(count["max_depth"],depth)
    if g.terminated:
        count["terminals"]+=1;assert g.winner in (0,1)
        return (1 if g.winner==0 else 0),[]
    assert depth<42 and count["nodes"]<400000
    actor=g.decision_player;legal=g.legal_actions()
    actions=[continuation(legal)] if fixed and actor==0 else sorted(legal,key=lambda a:(not(10<=a<40 and (a-10)%6==0),a!=0,a))
    optimum=None;path=None
    for a in actions:
        child=g.clone_game();child.step(a)
        value,line=solve(child,fixed,count,depth+1)
        if optimum is None or (value>optimum if actor==0 else value<optimum):
            optimum=value;path=[int(a),*line]
        # A terminal win for a maximizing actor or loss for a minimizing actor certifies this bound.
        if optimum==(1 if actor==0 else 0):break
    return optimum,path


def run(out):
    core=load_engine();reports={};views={}
    for world,hidden in (("targeted",BANISH),("sweep",SWEEP)):
        for name,reverse in (("left_first",False),("right_first",True)):
            g,spec=position(core,hidden,reverse)
            audit=json.loads(g.player_information(0));ob=bytes(g.observation_v6(0));mask=g.mask()
            attacks=[e["card"] for e in audit["observed_events"] if e["kind"]=="attack_declared"]
            assert attacks==([RIGHT,LEFT] if reverse else [LEFT,RIGHT])
            views[world,name]=(audit,ob,mask)
            actions={}
            for a in g.legal_actions():
                child=g.clone_game();child.step(a);rows={}
                for fixed in (False,True):
                    counter=Counter();v,line=solve(child,fixed,counter)
                    replay=g.clone_game()
                    for x in [a,*line]:
                        assert replay.mask()[x];replay.step(x)
                    assert replay.terminated and (replay.winner==0)==bool(v)
                    rows["shared_visible" if fixed else "perfect_state_upper"]=dict(value=v,witness=[int(a),*line],**counter)
                assert rows["shared_visible"]["value"]==rows["perfect_state_upper"]["value"]
                actions[str(a)]=rows
            scores={a:k["shared_visible"]["value"] for a,k in actions.items()}
            expected={"0":0,"1":int(hidden==BANISH),"2":int(hidden==SWEEP)}
            assert scores==expected,(scores,g.legal_actions())
            reports[world+"_"+name]=dict(spec=spec,seen_attackers=attacks,actions=actions)
    for name in ("left_first","right_first"):
        assert views["targeted",name]==views["sweep",name]
    p,x,m=views["sweep","left_first"];q,y,n=views["sweep","right_first"]
    differences=[k for k in p if p[k]!=q[k]]
    assert differences==["observed_events"] and m==n
    offsets=[i for i,(a,b) in enumerate(zip(x,y)) if a!=b]
    assert offsets and all(1408<=i<1408+24*12 for i in offsets),offsets
    # Signal convention is stipulated independently of the card rules.
    # Under a uniform prior, a symmetric q-accurate attack-order signal gives posterior q on its named world.
    priors=[dict(signal_accuracy=r,visible_history_win=max(r,1-r),snapshot_only_win=.5,
                 lost_value=max(r,1-r)-.5) for r in (0.,.2,.5,.8,1.)]
    atomic_json(out,dict(worlds=reports,same_view_across_hidden_types_for_each_signal=True,only_changed_audit_keys=differences,
        changed_v6_offsets=offsets,same_legal_mask=True,signal_policies=priors,
        scope="Two publicly observable attackers have the same printed attack and deal the same total face damage in either order. The prior is one half. Signal accuracy is a hypothetical, known opponent behavior parameter; the following combat and deck-out payoffs are certified by the native engine. Optimal response conditions on the order, which only enters recent history in these observations."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);run(p.parse_args().out)
