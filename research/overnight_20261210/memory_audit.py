"""Audit how often bounded visible evidence changes the engine's reanimation candidate distribution."""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction
import json
from pathlib import Path
import numpy as np
from rule_audit import walk
from runtime import load_engine,core_root

def distribution(deaths,cards,ceiling):
    pool=[cid for cid in deaths if cid in cards and cards[cid]["cost"] is not None and cards[cid]["cost"]<=ceiling]
    if not pool:return {}
    best=max(cards[cid]["cost"] for cid in pool)
    counts=Counter(cid for cid in pool if cards[cid]["cost"]==best);n=counts.total()
    return {cid:Fraction(k,n) for cid,k in counts.items()}

def run(trials,out):
    core=load_engine();bundle=json.loads((core_root()/"data/bundle.json").read_bytes())
    decks=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
    cards={c["card_id"]:c for c in bundle["cards"]}
    index=[0]+[c["card_id"] for c in bundle["cards"]]
    thresholds=defaultdict(set)
    for rule in bundle["rules"]:
        for n in walk(rule):
            if n.get("kind")=="reanimate":thresholds[rule["card_id"]].add(n["amount"])
    rng=np.random.default_rng(9104)
    stats=Counter();examples=[]
    from rule_memory import PublicRuleMemory
    costs={cid:c["cost"] for cid,c in cards.items() if c["cost"] is not None}
    def branches(g,actor,offset,depth):
        snapshot=json.loads(g.player_information(actor))
        events=snapshot["observed_events"][offset:]
        ids=[e["card"] for e in events if e["kind"]=="follower_summoned" and e["cause"]=="reanimate"]
        if ids or g.terminated or g.decision_player!=actor or snapshot["pending"] is None or depth<=0:return ids
        for action in g.legal_actions():
            child=g.clone_game();child.step(action);ids.extend(branches(child,actor,offset,depth-1))
        return ids
    for trial in range(trials):
        for i,da in enumerate(decks):
            for j,db in enumerate(decks):
                seed=573012+trial*997+i*7+j
                g=core.Game(da["card_ids"],da["class_id"],db["card_ids"],db["class_id"],seed)
                g.set_pov_recording(True);g.reset(seed);stats["games"]+=1
                casts=0
                while not g.terminated:
                    obs=g.observation_v4();legal=g.legal_actions();p=g.decision_player
                    cid_at=lambda pos:index[int.from_bytes(obs[pos:pos+2],"little")]
                    targets={z for a in legal if 1<=a<=9 for z in thresholds.get(cid_at(32+(a-1)*8),())}
                    if targets:
                        stats["decisions_with_playable_card"]+=1;casts+=1
                        hist=json.loads(g.player_information(p))["observed_events"]
                        def deaths(h):return [e["card"] for e in h if e["kind"]=="follower_destroyed" and e["owner"]==0]
                        dedicated=PublicRuleMemory(costs,from_opening=True);dedicated.observe(hist)
                        grave=[];untyped=[]
                        for k in range(32):
                            pos=304+3*k;flags=obs[pos+2]
                            if flags&(1<<5):untyped.append(cid_at(pos))
                            if (flags&7) in (2,3,4) and (flags&(1<<5)):grave.append(cid_at(pos))
                        for ceiling in targets:
                            truth=distribution(deaths(hist),cards,ceiling)
                            stats["threshold_queries"]+=1
                            if truth:stats["nonempty_full_pool"]+=1
                            exact,law=dedicated.reanimate(0,ceiling)
                            assert exact and law==truth
                            stats["dedicated_statistic_matches"]+=1
                            if truth and stats["verified_real_summons"]<180 and casts%3==1:
                                hand_actions=[a for a in legal if 1<=a<=9 and ceiling in thresholds.get(cid_at(32+(a-1)*8),())]
                                for a in hand_actions:
                                    branch=g.clone_game();branch.step(a)
                                    observed=branches(branch,p,len(hist),4)
                                    for summoned in observed:
                                        assert summoned in truth,(seed,ceiling,summoned,truth)
                                    stats["verified_real_summons"]+=len(observed)
                            for name,candidates in [("last_24_events",deaths(hist[-24:])),("last_32_events",deaths(hist[-32:])),("last_32_graveyard_with_cause",grave),("last_32_graveyard_all_followers",untyped)]:
                                est=distribution(candidates,cards,ceiling)
                                if est!=truth:
                                    stats[name+"_different"]+=1
                                    if len(examples)<15:examples.append(dict(seed=seed,turn=hist[-1]["turn"],seat=p,ceiling=ceiling,summary=name,
                                            full={k:float(v) for k,v in truth.items()},limited={k:float(v) for k,v in est.items()}))
                    g.step(int(rng.choice(legal)));stats["decisions"]+=1
                stats["games_with_eligible_decision"]+=bool(casts)
    data=dict(policy="uniform legal",trials=trials,seed=9104,stats=stats,examples=examples,
              meaning="A decision is counted if it can play a card containing a reanimate operation. This is an optional effect; no assumption is made about optimal play.")
    out.write_text(json.dumps(data,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--trials",type=int,default=12);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();run(a.trials,a.out)
