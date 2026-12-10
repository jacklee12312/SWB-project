"""Check a native public export across previously qualified normal hidden-world interventions."""
import argparse
from collections import Counter
import json
from pathlib import Path

from fusion_constructed import game
from runtime import core_root, load_engine, sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


def capture(core,decks,case):
    g=game(core,decks,case["seed"])
    for a in case["prefix"]:
        assert g.mask()[a]
        g.step(a)
    viewer=case["actor"]
    return g.player_information(viewer),g.observation_v8(viewer),g.mask(),json.loads(core.live_view(g,viewer,1771))


def differences(a,b):
    fields=[]
    for k in a:
        if k in ("me","opp"):
            fields.extend(k+"/"+name for name in sorted(a[k].keys()|b[k].keys()) if a[k].get(name)!=b[k].get(name))
        elif a[k]!=b[k]:
            fields.append(k)
    return fields


def run(out):
    core=load_engine();fixtures=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
    results={}
    for behavior in ("board","uniform"):
        bank=json.loads((RAW/f"mixed-lethal-bank-{behavior}.json").read_bytes())["cases"]
        for kind in ("opp_hand","own_draw"):
            data=json.loads((RAW/f"hidden-lethals-{behavior}-{kind}.json").read_bytes())
            counts=Counter();examples={};n=mismatches=0
            for res in data["cases"]:
                if not res["variants"]: continue
                c=bank[res["index"]];decks=[fixtures[c["own"]],fixtures[c["opponent"]]];ref=capture(core,decks,c)
                for v in res["variants"]:
                    seat=v["changed_seat"];cards=decks[seat]["card_ids"].copy()
                    i,j=v["swap"];cards[i],cards[j]=cards[j],cards[i]
                    changed=decks.copy();changed[seat]=dict(decks[seat],card_ids=cards)
                    alternate=capture(core,changed,c);assert ref[:3]==alternate[:3]
                    fields=differences(ref[-1],alternate[-1]);n+=1;mismatches+=bool(fields);counts.update(fields)
                    for field in fields:
                        side,key=field.split("/")
                        examples.setdefault(field,dict(seed=c["seed"],actor=c["actor"],swap=v["swap"],before=ref[-1][side].get(key),after=alternate[-1][side].get(key)))
            results[behavior+"-"+kind]=dict(pairs=n,exports_differ=mismatches,fields=dict(counts),first_examples=examples)
            print(behavior,kind,n,mismatches,counts,flush=True)
    atomic_json(out,dict(binding=sha(core.__file__),results=results,prior_history_proof="raw/hidden-lethals-qualification.json",
                        scope="Normal legal histories under fixed uniform and board behavior. Same viewer audit, v8 and executable mask at each qualified root. Same caller-chosen simulation seed for both exports."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);run(p.parse_args().out)
