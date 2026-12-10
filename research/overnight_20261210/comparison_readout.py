"""Apply a generic player-known conditional clue and cross-check exact physical draw counts."""
import argparse
import json
from math import comb
from pathlib import Path
from hand_comparison import HIGH,ZOE
from public_comparison import ObservedTopCosts,exact_cost_worlds,posterior
from runtime import core_root
from train import atomic_json


def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    raw=Path(__file__).resolve().parent/"raw";root=core_root()
    data=json.loads((raw/"hand-comparison.json").read_bytes())
    exact=data["constructed"]["exact"];threshold=data["constructed"]["own_threshold"]
    decks=json.loads((root/"data/decks/fixtures.json").read_bytes());deck=next(d["card_ids"] for d in decks if d["class_id"]==4)
    cost={r["card_id"]:r["cost"] for r in json.loads((root/"data/bundle.json").read_bytes())["cards"]}
    results={}
    for k,n in ((3,4),(3,5),(3,7),(3,9)):
        rows={}
        for tag,cid in (("high",HIGH),("zoe",ZOE)):
            worlds=exact_cost_worlds(deck,n,k,cost,cid)
            assert sum(worlds.values())==comb(40,n)
            conditioned={}
            for label,y in (("clear",True),("survives",False),("prior",None)):
                clue=ObservedTopCosts(0,k,threshold,True,y)
                filtered=posterior(worlds,clue);conditioned[label]=filtered
                if n==4:
                    assert filtered["compatible_hands"]==exact[label]["worlds"] and abs(filtered["probability"]-exact[label][tag])<1e-12
            rows[tag]=conditioned
        results[n]=rows
    proof=json.loads((raw/"comparison-memory.json").read_bytes())
    constraints=[]
    for first_clears,(own,theirs) in zip((True,False),proof["second_sums"]):
        start_own,low,high=proof["initial_sums"]
        first_other=low if first_clears else high
        actor=ObservedTopCosts(1,3,start_own,True,first_clears)
        defender=ObservedTopCosts(1,3,first_other,False,first_clears)
        assert actor.compatible(first_other) and not actor.compatible(high if first_clears else low)
        assert defender.compatible(start_own)
        constraints.append(dict(remembered_at_first_evolution=vars(actor),observed_opposite_seat=vars(defender),subsequent_real_cost_sums=[own,theirs]))
    atomic_json(a.out,dict(prior="Known original 40-card Dragon list, undeformed hand sampled uniformly; no action selection bias",
        enumerated_reference=exact["prior"]["worlds"],exact_posterior_by_hand_size=results,constraints=constraints,
        note="The function consumes an already distinguishable public outcome or an unknown marker and a private threshold belonging to this observer. It does not examine the opposing hand. No prior or recognized clue is injected into the production actor or the engine's legal mask. Historical constraints refer to the hand at their recorded decision."))
if __name__=="__main__":main()
