"""Exercise the real artifact recipe chain with ordinary Game commands and printed card identities."""
import argparse
import json
from pathlib import Path
from fusion_information import actions
from runtime import load_engine, sha
from train import atomic_json

FUTURE, PAST = 90071210, 90071220
STRIKER, FORTIFIER, ANALYTIC = 90072110, 90072120, 90071130
ALPHA, BETA, GAMMA, OMEGA = 90073110, 90073120, 90073130, 90074110
FILL = 10002120


def start(core, hand, opponent_hp=20):
    position = dict(seed=871007, turn=13, me=dict(class_id=7, pp=10, max_pp=10,
        turns_started=7, hand=hand, deck=[FILL] * 12),
        opp=dict(class_id=4, hp=opponent_hp, turns_started=6, deck=[FILL] * 12))
    game = core.scenario(json.dumps(position))
    game.set_pov_recording(True)
    return game


def hand_ids(g):
    return [c["card"] for c in json.loads(g.player_information(0))["self"]["hand"]]


def pick(core, g, match):
    return next((a for a,d in actions(core,g) if match(d)), None)


def fuse(core, g, slot, materials):
    """Return exact legal commands including turn advancement when the fuser already fused."""
    history=[]
    def step(a):
        assert a is not None and g.mask()[a], (a, actions(core, g))
        g.step(a);history.append(int(a))
    def opener(d):
        return d["type"]=="begin_fusion" and d["hand_slot"]==slot
    a=pick(core,g,opener)
    if a is None:
        step(0);step(0);a=pick(core,g,opener)
    step(a)
    for c in materials:
        def target(d):
            o=d.get("option") or {}
            return (o.get("target") or {}).get("card")==c and not o.get("selected",False)
        matches=[a for a,d in actions(core,g) if target(d)]
        assert matches,(c,actions(core,g))
        # A selected material is removed from selectable hand options or explicitly flagged.
        step(matches[0])
    step(pick(core,g,lambda d:(d.get("option") or {}).get("option_id")=="fusion:confirm"))
    return history


def run(out, strict):
    core=load_engine()
    cases=[
        ("natural-alpha-beta",[ALPHA,BETA], [([BETA],ALPHA)]),
        ("natural-alpha-gamma",[ALPHA,GAMMA], [([GAMMA],ALPHA)]),
        ("natural-alpha-identical",[ALPHA,BETA,BETA], [([BETA],ALPHA),([BETA],ALPHA)]),
        ("natural-alpha-both",[ALPHA,BETA,GAMMA], [([BETA,GAMMA],OMEGA)]),
        ("natural-alpha-split",[ALPHA,GAMMA,BETA], [([GAMMA],ALPHA),([BETA],OMEGA)]),
        ("striker-alpha-beta",[STRIKER,ANALYTIC,BETA], [([ANALYTIC],ALPHA),([BETA],ALPHA)]),
        ("fortifier-alpha-gamma",[FORTIFIER,ANALYTIC,GAMMA], [([ANALYTIC],ALPHA),([GAMMA],ALPHA)]),
        ("striker-alpha-both",[STRIKER,ANALYTIC,BETA,GAMMA], [([ANALYTIC],ALPHA),([BETA,GAMMA],OMEGA)]),
        ("striker-alpha-repeated-then-other",[STRIKER,ANALYTIC,BETA,BETA,GAMMA],
            [([ANALYTIC],ALPHA),([BETA],ALPHA),([BETA],ALPHA),([GAMMA],OMEGA)]),
        ("future-gear-one",[FUTURE,PAST,ANALYTIC], [([PAST],STRIKER),([ANALYTIC],ALPHA)]),
        ("past-gear-two",[PAST,FUTURE,ANALYTIC,PAST], [([FUTURE],FORTIFIER),([ANALYTIC,PAST],BETA)]),
        ("future-gear-three",[FUTURE,PAST,STRIKER], [([PAST],STRIKER),([STRIKER],GAMMA)]),
    ]
    records=[]
    for name,hand,stages in cases:
        g=start(core,hand);points=[]
        for mats,exp in stages:
            commands=fuse(core,g,0,mats)
            actual=hand_ids(g)[0]
            points.append(dict(materials=mats,commands=commands,expected=exp,actual=actual))
            if actual != exp:break
        records.append(dict(name=name,initial=hand,points=points,passed=all(p["expected"]==p["actual"] for p in points) and len(points)==len(stages)))
    failures=[r["name"] for r in records if not r["passed"]]
    atomic_json(out,dict(binding=sha(core.__file__),cases=records,failures=failures,passed=len(records)-len(failures),
        scope="Imported positions. Each hand slot is advanced exclusively via legal Game commands. A transform starts a new printed fusion recipe. A recipe may retain contributions from prior turns of that same form.",
        references=["https://shadowverse-wb.com/ja/deck/cardslist/card/?card_id=90073110","https://game8.jp/shadowverse-beyond/698843","https://gamewith.net/shadowverse-wb/68993"]))
    print(len(records),"cases",len(failures),"failures",failures)
    if strict:assert not failures


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--strict",action="store_true")
    a=p.parse_args();run(a.out,a.strict)
