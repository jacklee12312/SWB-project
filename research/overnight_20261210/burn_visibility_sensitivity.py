"""Requalify hidden-world outcomes under the counterfactual that all overdraw identities are public."""
from collections import Counter
import json
from pathlib import Path

from fusion_constructed import game
from hidden_line_robustness import walk
from runtime import core_root,load_engine,sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


def disclosure(core,decks,case):
    g=game(core,decks,case["seed"])
    for move in case["prefix"]:
        assert g.mask()[move];g.step(move)
    actor=case["actor"]
    a=json.loads(g.player_information(actor));b=json.loads(g.player_information(1-actor))
    burned=[e for e in b["observed_events"] if e["kind"]=="card_burned" and e["owner"]==0]
    seen=[(i,e) for i,e in enumerate(a["observed_events"]) if e["kind"]=="card_burned" and e["owner"]==1]
    assert len(seen)==len(burned)
    ids=[]
    for (i,event),private in zip(seen,burned):
        assert (event["turn"],event["cause"])==(private["turn"],private["cause"]) and private["card"] is not None
        assert event["card"] is None
        ids.append((i,event["turn"],private["card"]))
    return ids,g


def run():
    core=load_engine();fixtures=json.loads((core_root()/"data/decks/fixtures.json").read_bytes());results={};lost=[]
    for behavior in ("board","uniform"):
        bank=json.loads((RAW/f"mixed-lethal-bank-{behavior}.json").read_bytes())["cases"]
        for kind in ("opp_hand","own_draw"):
            archive=json.loads((RAW/f"hidden-lethals-{behavior}-{kind}.json").read_bytes());stats=Counter()
            for row in archive["cases"]:
                if not row["variants"]:continue
                case=bank[row["index"]];ds=[fixtures[case["own"]],fixtures[case["opponent"]]]
                base,_=disclosure(core,ds,case);retained=0
                for v in row["variants"]:
                    ds2=ds.copy();who=v["changed_seat"];ids=ds[who]["card_ids"].copy()
                    i,j=v["swap"];ids[i],ids[j]=ids[j],ids[i];ds2[who]=dict(ds[who],card_ids=ids)
                    extra,g=disclosure(core,ds2,case)
                    real=walk(g,case["actor"],row["witness"]);assert real==v["outcome"]
                    stats["pairs"]+=1;stats["roots_branches_with_burn"]+=bool(extra)
                    if base!=extra:
                        stats["distinguished"]+=1
                        lost.append(dict(behavior=behavior,kind=kind,seed=case["seed"],swap=v["swap"],before=base,after=extra,won=real["won"]))
                    else:
                        retained+=1;stats["qualified"]+=1;stats["won"]+=real["won"];stats["failed"]+=not real["won"]
                stats["original_roots"]+=1;stats["roots_remaining"]+=bool(retained)
            results[behavior+"-"+kind]=dict(stats);print(behavior,kind,stats,flush=True)
    atomic_json(RAW/"burn-visibility-sensitivity.json",dict(binding=sha(core.__file__),results=results,excluded=lost,
        client_assumption="Counterfactual additional disclosure: the opponent sees every full-hand burn's identity and time, not only its occurrence, owner, and cause. The owner's complete private event log is used exclusively for this offline identification. All alternative witnesses were physically run again.",
        source="raw/hidden-lethals-qualification.json",rules_reference="https://shadowverse-wb.com/en/system/cardbattle/battle/",
        limit="Official rules establish the hand limit and loss of excess cards. No timestamped, paired, ordinary two-client recording of rival burn identities was available. The comparison tests both information conventions without assigning a client ruling."))


if __name__=="__main__":run()
