"""Construct two public histories, then compare all 2,816 input bytes and the same cast."""
import argparse
import hashlib
import json
from pathlib import Path
from runtime import load_engine
from rule_memory import PublicRuleMemory

CURSE=10051310
VICTIMS=(10001110,90021120)
FILLER=10002120

def exercise(core,victim):
    spec={"seed":3719,"turn":9,
          "me":{"class_id":5,"pp":10,"max_pp":10,"turns_started":5,"evo":0,"super_evo":0,
                "hand":[CURSE]+[FILLER]*8,"deck":[FILLER]*40,
                "board":[{"card":victim,"atk":1,"hp":1,"can_attack":True}]},
          "opp":{"class_id":2,"pp":10,"max_pp":10,"turns_started":4,"evo":0,"super_evo":0,
                 "deck":[FILLER]*40,"board":[{"card":FILLER,"atk":2,"hp":20}]}}
    g=core.scenario(json.dumps(spec));g.set_pov_recording(True)
    assert 11 in g.legal_actions()
    g.step(11)
    for _ in range(64):
        assert not g.terminated and 0 in g.legal_actions()
        g.step(0)
    assert g.decision_player==0 and not g.terminated
    info=json.loads(g.player_information(0))
    memory=PublicRuleMemory({VICTIMS[0]:2,VICTIMS[1]:1,FILLER:7},from_opening=False)
    memory.observe(info["observed_events"])
    _,observed=memory.reanimate(0,2)
    before=g.observation_v4();legal=g.legal_actions()
    memory_bytes=g.observation_v5()[len(before):] if hasattr(g,'observation_v5') else None
    assert 1 in legal
    g.step(1)
    cases=[]
    for action in g.legal_actions():
        child=g.clone_game();child.step(action)
        events=json.loads(child.player_information(0))["observed_events"][len(info["observed_events"]):]
        summoned=[e["card"] for e in events if e["kind"]=="follower_summoned" and e["cause"]=="reanimate"]
        if summoned:cases.append((action,summoned))
    assert len(cases)==1 and cases[0][1]==[victim],(victim,cases)
    return before,legal,{"destroyed":victim,"events":len(info["observed_events"]),
           "memory_sha256":hashlib.sha256(memory_bytes).hexdigest() if memory_bytes is not None else None,
           "audit_deaths":info.get("public_deaths"),
           "observed_reanimate_law":{str(k):str(v) for k,v in observed.items()},
           "observed_own_graveyard_size":len(info["self"]["graveyard"]) if "self" in info else None,
           "option_action":cases[0][0],"actual_summons":cases[0][1]}

def main(out):
    core=load_engine()
    x,y=[exercise(core,v) for v in VICTIMS]
    different=[i for i,(a,b) in enumerate(zip(x[0],y[0])) if a!=b]
    data=dict(equal_entire_observation=x[0]==y[0],equal_legal_actions=x[1]==y[1],
              different_bytes=different,sha256=[hashlib.sha256(v[0]).hexdigest() for v in (x,y)],
              rules_result=[v[2] for v in (x,y)],sequence="One combat death followed by 64 passes with full own hand; cast Chaos Curse and choose Reanimate.")
    if hasattr(core,"OBS_V5_SIZE"):
        data["different_memory_observations"]=x[2]["memory_sha256"]!=y[2]["memory_sha256"]
        assert data["different_memory_observations"]
    out.write_text(json.dumps(data,indent=2)+"\n")
    if different or x[1]!=y[1] or x[2]["option_action"]!=y[2]["option_action"]:raise AssertionError(data)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args().out)
