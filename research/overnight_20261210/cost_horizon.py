"""A real temporary set-to-zero conceals two different permanent costs until the turn ends."""
import argparse
import json
from pathlib import Path

from runtime import load_engine,core_root,sha
from train import atomic_json

MARY=10441120
VANILLA=10002120


def views(g,viewer):
    return json.loads(g.player_information(viewer)),bytes(g.observation_v6(viewer))


def make(core,cost):
    spec=dict(seed=946207,turn=13,first=0,
        me=dict(class_id=4,hp=14,pp=0,max_pp=9,super_evo=1,turns_started=7,
                extra_pp_available=False,hand=[MARY,VANILLA],hand_info=[dict(cost=cost),dict(cost=10)],
                board=[dict(kind="unit",card=10101120,atk=1,hp=3)],deck=[VANILLA]*4),
        opp=dict(class_id=2,hp=13,pp=0,max_pp=8,turns_started=6,extra_pp_available=False,deck_count=5))
    g=core.live_position(json.dumps(spec));g.set_pov_recording(True)
    return g,spec


def run(out):
    core=load_engine();positions=[];records=[]
    for initial in (0,1):
        g,spec=make(core,initial)
        pre,op=views(g,0);assert pre["self"]["hand"][0]["cost"]==initial
        actions={a:json.loads(core.describe_action(g,a)) for a in g.legal_actions()}
        sup=next(a for a,d in actions.items() if d.get("type")=="super_evolve")
        g.step(sup)
        mid,z=views(g,0);other,oz=views(g,1);mask=g.mask()
        assert mid["self"]["hand"][0]["cost"]==0
        assert any(m[0]=="set" and m[1]==0 and m[2]=="until_end_of_turn" for m in mid["self"]["hand"][0]["cost_modifiers"])
        g.step(0);after,az=views(g,0);assert after["self"]["hand"][0]["cost"]==initial
        g.step(0);assert g.decision_player==0 and g.mask()[2];g.step(2)
        final,fz=views(g,0)
        assert final["self"]["pp"]==0 and bool(g.mask()[1])==(initial==0)
        pos=dict(mid=mid,packed=z,opponent=other,opp_packed=oz,mask=mask)
        positions.append(pos)
        records.append(dict(imported=spec,super_evolution=sup,actions_after=[0,0,2],
            initial_cost=initial,at_match=mid["self"]["hand"][0],
            cost_after_end=after["self"]["hand"][0]["cost"],final_pp=final["self"]["pp"],final_legal=g.legal_actions(),
            packed_projection_sha=__import__("hashlib").sha256(z).hexdigest()))
    p,q=positions
    assert p["mask"]==q["mask"] and p["opponent"]==q["opponent"] and p["opp_packed"]==q["opp_packed"]
    fields=[k for k in p["mid"] if p["mid"][k]!=q["mid"][k]]
    assert fields==["self"]
    sub=[k for k in p["mid"]["self"] if p["mid"]["self"][k]!=q["mid"]["self"][k]]
    assert sub==["hand"]
    different=[i for i,(a,b) in enumerate(zip(p["packed"],q["packed"])) if a!=b]
    atomic_json(out,dict(binding=sha(core_root()/"python/swb_core.pyd"),rows=records,only_disclosure_difference="own hand cost_modifiers",
        identical_actor_mask_at_match=True,identical_opponent_all_views=True,differing_actor_input_bytes=different,
        scope="Matched imported permanent costs, followed by an actual Dragoncraft super-evolution and the printed 梅格的挚友·玛丽亲 listener setting its cost to zero until end of turn. After the same two passes and ten-PP payment, real legal choices differ. Import establishes the two starting costs; it does not prove those exact openings occurred during normal matchmaking."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);run(p.parse_args().out)
