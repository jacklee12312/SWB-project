"""Audit-only cross-check: compare POV guarantees with the hidden multiset, never pass it to a policy."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from runtime import core_root,load_engine

def run(out,trials):
    core=load_engine();decks=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
    decisions=checks=games=0;counts=Counter();rng=np.random.default_rng(4513)
    for trial in range(trials):
        for i,a in enumerate(decks):
            for j,b in enumerate(decks):
                seed=885213+1009*trial+7*i+j
                g=core.Game(a["card_ids"],a["class_id"],b["card_ids"],b["class_id"],seed)
                g.set_pov_recording(True);g.reset(seed);games+=1
                for t in range(2001):
                    if t%3==0 or g.terminated:
                        information=[json.loads(g.player_information(p)) for p in (0,1)]
                        for owner in (0,1):
                            cards=json.loads(g.fingerprint())["state"]["players"][owner]["deck"]
                            truth=Counter(c if isinstance(c,int) else c["definition"] for c in cards)
                            for viewer in (0,1):
                                bound=information[viewer]["deck_knowledge"][int(owner!=viewer)]
                                lower=Counter({int(key):v for key,v in bound["lower"].items()})
                                assert not (lower-truth), (seed,t,viewer,owner,lower-truth)
                                assert truth.total()-lower.total()==bound["unknown_slots"]
                                assert bool(truth==lower)==bound["exact"]
                                counts[f"{'own' if viewer==owner else 'opponent'}_{'exact' if bound['exact'] else 'partial'}"]+=1
                                checks+=1
                    if g.terminated: break
                    action=int(rng.choice(g.legal_actions()));g.step(action);decisions+=1
                else: raise RuntimeError("2000-decision limit reached")
    out.write_text(json.dumps(dict(games=games,decisions=decisions,checks=checks,by_view=counts,seed=4513,
        definition="Four directional checks per sampled state against debug-only sorted ground truth; every third decision and terminal."),indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--trials",type=int,default=4)
    a=p.parse_args();run(a.out,a.trials)
