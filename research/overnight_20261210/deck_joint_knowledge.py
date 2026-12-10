"""Compare public pointwise bounds with the exact joint inventory after a disclosed deck replacement."""
import argparse
from collections import Counter
from itertools import product
import hashlib
import json
from math import comb, log2, prod
from pathlib import Path

from runtime import core_root, load_engine
from train import atomic_json


def known_law(counts, draws):
    law={}
    for removed in product(*(range(c+1) for c in counts)):
        if sum(removed)==draws:
            remaining=tuple(a-b for a,b in zip(counts,removed))
            law[remaining]=prod(comb(a,b) for a,b in zip(counts,removed))/comb(sum(counts),draws)
    return law


def run(out, seeds):
    core=load_engine()
    bundle=json.loads((core_root()/"data/bundle.json").read_bytes())
    from rule_audit import walk
    cards={c["card_id"]:c for c in bundle["cards"]}
    source=10104120
    op=next(n for r in bundle["rules"] if r["card_id"]==source for n in walk(r) if n.get("kind")=="replace_deck")
    assert op["shuffle"]
    base=Counter(op["card_ids"]);ids=sorted(base);counts=tuple(base[i] for i in ids)
    laws=[known_law(counts,t) for t in range(5)]
    observations=[set() for _ in laws];outcomes=[Counter() for _ in laws]
    bounds=[None for _ in laws]
    for seed in range(3793013,3793013+seeds):
        spec={"seed":seed,"turn":15,"me":{"class_id":2,"pp":10,"max_pp":10,"turns_started":8,
                                           "hand":[source],"deck":[10002120]*7},
              "opp":{"class_id":1,"turns_started":7,"deck":[10002120]*12}}
        g=core.scenario(json.dumps(spec))
        g.set_pov_recording(True)
        assert g.mask()[1]
        g.step(1)
        for t,law in enumerate(laws):
            # Give the observer a real decision after the owner ends the turn without acting.
            assert g.decision_player==0 and g.mask()[0]
            g.step(0)
            assert g.decision_player==1
            data=g.player_information(1).encode()
            pov=json.loads(data)
            projected=pov["deck_knowledge"][1]
            assert all(e["card"] is None for e in pov["observed_events"] if e["owner"]==1 and e["kind"]=="card_drawn")
            observations[t].add(hashlib.sha256(data+g.observation_v6(1)+g.mask()).hexdigest())
            low=tuple(projected["lower"].get(str(i),0) for i in ids)
            assert low==tuple(min(v[j] for v in law) for j in range(len(ids)))
            bounds[t]=(low,projected["unknown_slots"])
            # Independent offline label available from the deck owner's entitled interface.
            truth=json.loads(g.player_information(0))["deck_knowledge"][0]
            assert truth["exact"]
            actual=tuple(truth["lower"].get(str(i),0) for i in ids)
            assert actual in law and sum(actual)==sum(counts)-t
            outcomes[t][actual]+=1
            if t+1<len(laws):
                assert g.mask()[0]
                g.step(0)
    rows=[]
    for t,law in enumerate(laws):
        low,unknown=bounds[t]
        size=sum(counts)-t
        # Restrict even the relaxed model to the correct finite support of card identities.
        # The actor's bounded list alone does not provide this extra support information.
        relaxed=sum(sum(v)==size for v in product(*(range(n,size+1) for n in low)))
        rows.append(dict(hidden_draws=t,deck_size=size,public_lower_counts=low,unknown_slots=unknown,
                         exact_joint_support=len(law),marginal_lower_plus_size_support=relaxed,
                         guaranteed_distinct_types=min(sum(k>0 for k in v) for v in law),seen_joint_outcomes=len(outcomes[t]),
                         observed_public_signatures=len(observations[t]),example_signature=min(observations[t]),
                         total_variation=.5*sum(abs(outcomes[t][v]/seeds-p) for v,p in law.items()),
                         entropy_bits=-sum(p*log2(p) for p in law.values()),
                         configurations=[dict(counts=k,probability=v,observed=outcomes[t][k]) for k,v in law.items()]))
    atomic_json(out,dict(source_card=source,source_name=cards[source]["name"],identities=ids,starting_counts=counts,
                         first_seed=3793013,seeds=seeds,rows=rows,
                         scope="Real printed deck replacement and ordinary hidden draws from an imported late position. Both players pass after replacement. The public history identifies the four-card support and original known composition. Exact uniform shuffle law; no opponent action-selection evidence here. This card is outside the seven training lists. A deficiency of the pointwise lower-count summary alone is not a full v6 byte collision."))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",type=int,default=4000)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();run(a.out,a.seeds)
