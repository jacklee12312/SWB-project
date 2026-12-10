"""Can the observer tell which stage of a publicly visible turn-end ability will resolve?"""
import argparse
import hashlib
import json
from pathlib import Path
from artifact_stages import pick
from fusion_information import actions
from runtime import load_engine,sha
from train import atomic_json

CITY=10703210
FUSER=10933110
FILL=10002120


def compare(games,viewer):
    left,right=[json.loads(g.player_information(viewer)) for g in games]
    packed=[g.observation_v7(viewer) for g in games]
    newer=[]
    if hasattr(games[0],"observation_v8"):
        newer=[g.observation_v8(viewer) for g in games]
        assert all(v[:3060]==u and len(v)==3172 for v,u in zip(newer,packed))
    return dict(full_view_differences=[k for k in left if left[k]!=right[k]],
        v8_differences=[i for i,(a,b) in enumerate(zip(*newer)) if a!=b] if newer else None,
        identical_events=left["observed_events"]==right["observed_events"],
        packed_differences=[i for i,(a,b) in enumerate(zip(*packed)) if a!=b],packed_sha=[hashlib.sha256(b).hexdigest() for b in packed],
        same_mask=games[0].mask()==games[1].mask(),boards=[j["self" if viewer==0 else "opponent"]["board"] for j in (left,right)])


def need(core,g,pred):
    a=pick(core,g,pred)
    assert a is not None,(actions(core,g),json.loads(g.player_information(0))["self"])
    return a


def choose(g,core,pred):
    a=need(core,g,pred);g.step(a);return a


def play(g,core):
    return choose(g,core,lambda d:d["type"]=="play" and d["card"]==CITY)


def engage(g,core,slot):
    a=choose(g,core,lambda d:d["type"]=="activate" and d["board_slot"]==slot and d["card"]==CITY)
    b=choose(g,core,lambda d:((d.get("option") or {}).get("target") or {}).get("card")==FILL)
    return [a,b]


def run(out):
    core=load_engine()
    position=dict(turn=13,seed=738503,me=dict(class_id=3,hp=12,pp=10,max_pp=10,turns_started=7,
        hand=[CITY,CITY,FILL,FILL,FUSER],deck=[FILL]*10),
        opp=dict(class_id=4,hp=2,pp=10,max_pp=10,turns_started=6,deck=[FILL]*10))
    g=core.scenario(json.dumps(position));g.set_pov_recording(True)
    prefix=[play(g,core),*engage(g,core,0)]
    for _ in range(2):g.step(0);prefix.append(0)
    prefix.append(play(g,core))
    worlds=[g.clone_game(),g.clone_game()]
    branches=[engage(worlds[0],core,0),engage(worlds[1],core,1)]
    after_engage={str(p):compare(worlds,p) for p in (0,1)}
    for w in worlds:w.step(0);w.step(0)
    after_return={str(p):compare(worlds,p) for p in (0,1)}
    # Both cities triggered twice/once before the younger or older city expires.
    boards=after_return["0"]["boards"]
    assert all(len(b)==1 for b in boards) and {k:v for k,v in boards[0][0].items() if k!="public_form_history"}=={k:v for k,v in boards[1][0].items() if k!="public_form_history"}
    nav=[]
    for _ in range(20):
        for pred in (lambda d:d["type"]=="begin_fusion" and d["card"]==FUSER,
                     lambda d:(d.get("option") or {}).get("option_id")=="fusion:cancel"):
            a=[need(core,w,pred) for w in worlds];assert a[0]==a[1]
            for w in worlds:w.step(a[0])
            nav.append(a[0])
    before={str(p):compare(worlds,p) for p in (0,1)}
    assert all(v["same_mask"] and not v["packed_differences"] for v in before.values())
    if hasattr(core,"OBS_V8_SIZE"):
        assert all(v["v8_differences"] and "observed_events" in v["full_view_differences"] for v in before.values())
        assert [b[0]["public_form_history"]["public_periods"][0][1] for b in before["0"]["boards"]]==[2,1]
    results=[]
    for w in worlds:
        audit=json.loads(w.player_information(0));last=w.step(0);after=json.loads(w.player_information(0))
        results.append(dict(hp_before=[audit["self"]["hp"],audit["opponent"]["hp"]],hp_after=[after["self"]["hp"],after["opponent"]["hp"]],
            terminal=bool(last[1]),winner=w.winner if last[1] else None,board_after=[c["card"] for c in after["self"]["board"]]))
    assert results[0]["terminal"] and results[0]["winner"]==0 and not results[1]["terminal"]
    atomic_json(out,dict(binding=sha(core.__file__),spec=position,prefix=prefix,branches=branches,common_after=[0,0,*nav],next_action=0,
        immediate=after_engage,after_owner_turn_starts=after_return,before_decision=before,results=results,
        references=["https://shadowverse-wb.com/en/deck/cardslist/card/?card_id=10703210"],
        scope="Imported Runecraft hand with two copies of neutral City of Babelon and a Runecraft fuser. Both cities enter by playing their printed cards, without injecting counters. Branches activate the older/younger physical city and discard the same follower. One city expires on the next own turn. Same END_TURN visits the third ability (2 damage to enemy leader) or the second (heal owner 2). The original Nightmare list uses one copy."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);run(p.parse_args().out)
