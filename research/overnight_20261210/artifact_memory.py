"""An owner can remember which of two same-name cards received beta or gamma."""
import argparse
import hashlib
import json
from pathlib import Path
from artifact_stages import ALPHA,BETA,GAMMA,OMEGA,STRIKER,ANALYTIC,start,fuse,hand_ids,pick
from runtime import load_engine,sha
from train import atomic_json


def inspect(g):
    full=json.loads(g.player_information(0))
    return dict(hand=hand_ids(g),full=full,mask=g.mask(),v6=g.observation_v6(0),
                v7=g.observation_v7(0) if hasattr(g,"observation_v7") else None)


def compare(games):
    x,y=[inspect(g) for g in games]
    def diff(a,b):return [i for i,(l,r) in enumerate(zip(a,b)) if l!=r]
    return dict(same_hand=x["hand"]==y["hand"],different_full_fields=[k for k in x["full"] if x["full"][k]!=y["full"][k]],
        different_model_bytes=diff(x["v6"],y["v6"]),same_mask=x["mask"]==y["mask"],
        v6_sha256=[hashlib.sha256(z["v6"]).hexdigest() for z in (x,y)],
        different_v7_bytes=diff(x["v7"],y["v7"]) if x["v7"] else None)


def run(out):
    core=load_engine()
    hand=[ALPHA,ALPHA,BETA,GAMMA,BETA,STRIKER,ANALYTIC]
    games=[start(core,hand,opponent_hp=10) for _ in range(2)]
    before=compare(games);assert not before["different_full_fields"]
    histories=[]
    for g,ordered in zip(games,((BETA,GAMMA),(GAMMA,BETA))):
        histories.append([*fuse(core,g,0,[ordered[0]]),*fuse(core,g,1,[ordered[1]])])
    immediate=compare(games);assert immediate["same_hand"] and immediate["same_mask"]
    common=[]
    for _ in range(20):
        for pred in (lambda d:d["type"]=="begin_fusion" and d["card"]==STRIKER,
                     lambda d:(d.get("option") or {}).get("option_id")=="fusion:cancel"):
            choices=[pick(core,g,pred) for g in games]
            assert choices[0] is not None and choices[0]==choices[1]
            for g in games:g.step(choices[0])
            common.append(choices[0])
    for _ in range(2):
        for g in games:assert g.mask()[0];g.step(0)
        common.append(0)
    pending=compare(games)
    assert pending["same_mask"] and pending["same_hand"] and not pending["different_model_bytes"] and pending["different_full_fields"]
    outcomes=[]
    for g in games:
        payoffs=[]
        for slot in (0,1):
            test=g.clone_game()
            sequence=fuse(core,test,slot,[BETA])
            result=hand_ids(test)[slot]
            if result==OMEGA:
                play=pick(core,test,lambda d:d["type"]=="play" and d["card"]==OMEGA)
                assert play is not None;test.step(play)
                attack=pick(core,test,lambda d:d["type"]=="attack" and d["attacker"]==OMEGA and d["target"]["zone"]=="leader")
                assert attack is not None;test.step(attack)
                sequence += [play,attack]
                assert test.terminated and test.winner==0
            else:
                assert result==ALPHA and not test.terminated and OMEGA not in hand_ids(test)
                # Registered fallback ends turn when the plan failed to create Omega.
                test.step(0);sequence.append(0)
                assert not test.terminated
            payoffs.append(dict(fuser_slot=slot,result=result,commands=sequence,same_turn_win=test.terminated and test.winner==0))
        outcomes.append(payoffs)
    assert [[int(x["same_turn_win"]) for x in row] for row in outcomes]==[[0,1],[1,0]]
    continuation=[fuse(core,g,0,[BETA]) for g in games]
    final=[hand_ids(g)[0] for g in games];assert final==[ALPHA,OMEGA] and continuation[0]==continuation[1]
    if pending["different_v7_bytes"] is not None:assert len(pending["different_v7_bytes"])>0 and min(pending["different_v7_bytes"])>=2988
    atomic_json(out,dict(binding=sha(core.__file__),hand=hand,initial=before,immediate=immediate,private_commands=histories,
        common=common,predecision=pending,continuation=continuation[0],actual=final,same_turn_plan_payoffs=outcomes,
        equal_prior_best_of_two_plans=dict(v6=.5,complete_history=1),equal_two_world_outcome_entropy_bits=dict(v6=1,complete_history=0),
        scope="Imported hand with two Alpha of identical printed identity. Each receives exactly one of Beta and Gamma. The two assignments give the same hand, legal moves and old packed actor input after 40 open/cancel commands and two turns. A fresh Beta consumes identically; only one Alpha becomes Omega. Demonstrates insufficiency, not natural frequency."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True,type=Path);run(p.parse_args().out)
