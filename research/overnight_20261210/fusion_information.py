"""Independent histories for ordinary hidden fusion, public artifact transformation, and duplicate plays."""
import argparse
import json
from pathlib import Path

from runtime import core_root,load_engine
from train import atomic_json

FUSER=10933110
A,B=10032120,10032310


def actions(core,g):
    return [(a,json.loads(core.describe_action(g,a))) for a in g.legal_actions()]


def move(core,g,predicate):
    matches=[a for a,d in actions(core,g) if predicate(d)]
    assert len(matches)==1,(matches,actions(core,g))
    g.step(matches[0])


def active_views(g,observer):
    return json.loads(g.player_information(observer)),bytes(g.observation_v6(observer))


def source_hand(fuser,known,material_ids):
    ids=[fuser,*material_ids]
    return dict(class_id=3,pp=10,max_pp=10,turns_started=8,hand=ids,
                hand_info=[{"public_known":flag} for flag in [False,*known]],deck=[10002120]*12)


def compare(core,which,known,fuser=FUSER,mats=(A,B),play=False):
    spec=dict(turn=15,seed=161303,me=source_hand(fuser,known,mats),opp=dict(class_id=4,turns_started=7,deck=[10002120]*12))
    g=core.live_position(json.dumps(spec));g.set_pov_recording(True)
    views=[active_views(g,1)]
    if play:
        move(core,g,lambda d:d["type"]=="play" and d.get("hand_slot")==which+1 and d.get("mode")=="normal")
    else:
        move(core,g,lambda d:d["type"]=="begin_fusion");views.append(active_views(g,1))
        move(core,g,lambda d:(d.get("option") or {}).get("target",{} ) is not None and
             ((d.get("option") or {}).get("target") or {}).get("slot")==which+1)
        views.append(active_views(g,1))
        move(core,g,lambda d:(d.get("option") or {}).get("option_id")=="fusion:confirm")
    views.append(active_views(g,1))
    if not g.terminated:
        move(core,g,lambda d:d["type"]=="end_turn")
        assert g.decision_player==1
        views.append(active_views(g,1))
    return views,active_views(g,0),list(g.legal_actions())


def trial(core,known,**kw):
    left,owner0,legal0=compare(core,0,known,**kw)
    right,owner1,legal1=compare(core,1,known,**kw)
    frames=[]
    for (p,x),(q,y) in zip(left,right):
        frames.append(dict(differing_audit_keys=[k for k in p if p[k]!=q[k]],differing_input_bytes=[i for i,(u,v) in enumerate(zip(x,y)) if u!=v],
                           known_left=p["known_enemy_hand"],known_right=q["known_enemy_hand"],same_events=p["observed_events"]==q["observed_events"]))
    return dict(frames=frames,same_observer_legal=legal0==legal1,owner_hand_different=owner0[0]["self"]["hand"]!=owner1[0]["self"]["hand"],
                owner_history_different=owner0[0]["observed_events"]!=owner1[0]["observed_events"])


def run(out):
    core=load_engine()
    tests={"ordinary_one_prior_reveal":trial(core,[True,False]),"ordinary_two_prior_reveals":trial(core,[True,True]),
           "ordinary_no_reveal":trial(core,[False,False]),
           "duplicate_public_play":trial(core,[True,False],mats=(10002120,10002120),play=True)}
    for name,row in tests.items():
        assert row["same_observer_legal"] and row["frames"][0]["differing_audit_keys"]==[]
        if name.startswith("ordinary"):
            assert row["owner_hand_different"] and row["owner_history_different"]
    atomic_json(out,dict(tests=tests,scope="Ordinary nontransforming fusion names the fuser and material count under the existing repository contract. Current research observation releases a multiset, not the live-view slots. Client-side visibility of physical slots during fusion or play needs separate confirmation. Two identical public plays are only observation-equivalent under the hidden-slot convention."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True)
    run(p.parse_args().out)
