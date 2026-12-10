"""Compare the public live-position export in replayable, observer-equivalent fusion histories."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from fusion_constructed import game
from runtime import core_root,load_engine,sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


def replay(core,decks,commands,seed,viewer):
    w=game(core,decks,seed);trace=[]
    for a in [*commands,None]:
        info=w.player_information(viewer).encode()
        visible=w.observation_v8(viewer)
        trace.append((hashlib.sha256(info).hexdigest(),hashlib.sha256(visible).hexdigest(),
                      w.mask() if w.decision_player==viewer else None,
                      core.describe_action(w,a) if a is not None and w.decision_player==viewer else None))
        if a is not None:assert w.mask()[a];w.step(a)
    return w,trace


def field_differences(a,b):
    return [k for k in a if a[k]!=b[k]]


def audit(out):
    source=RAW/"fusion-constructed-v63.json";bank=json.loads(source.read_bytes());core=load_engine();rows=[];changes=Counter()
    for c in bank["cases"]:
        sides=[replay(core,bank["decks"],c["common"]+p,c["seed"],1) for p in c["private_branches"]]
        a,b=[w for w,_ in sides];same=sides[0][1]==sides[1][1]
        assert same and a.decision_player==b.decision_player==1
        audit=json.loads(a.player_information(1));assert a.player_information(1)==b.player_information(1) and a.mask()==b.mask()
        exports=[json.loads(core.live_view(w,1,319711)) for w in (a,b)]
        first,second=exports
        different={k:field_differences(first[k],second[k]) for k in ("me","opp")}
        for side,fields in different.items():changes.update([side+"/"+k for k in fields])
        oracle_hands=[[h["card"] for h in json.loads(w.player_information(0))["self"]["hand"]] for w in (a,b)]
        assert sorted(oracle_hands[0])!=sorted(oracle_hands[1])
        rows.append(dict(seed=c["seed"],boundaries=len(sides[0][1]),unknown_material=c["unknown_material"],guaranteed=audit["known_enemy_hand"],
                         differences=different,live_hands=[f["opp"]["hand"] for f in exports],live_known=[f["opp"].get("known_hand",[]) for f in exports],
                         hidden_counts=[f["opp"]["hand_hidden"] for f in exports],true_owner_hands=oracle_hands,identical=first==second))
    atomic_json(out,dict(binding=sha(core.__file__),source=sha(source),world_pairs=len(rows),observer_equivalent=sum(r["boundaries"] for r in rows),
                         differing_exports=sum(not r["identical"] for r in rows),fields=dict(changes),cases=rows,
                         scope="Two normal constructed legal paths generate two publicly known Fairies and privately fuse either a Fairy or an unknown eligible card. On every boundary compare the nonacting viewer's complete audit, packed v8, legal mask when they decide, and own chosen command semantics. The viewer's public evidence after either path is identical. The full owner hand and the two alternative outcomes are used only to label this diagnostic."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True,type=Path);audit(p.parse_args().out)
