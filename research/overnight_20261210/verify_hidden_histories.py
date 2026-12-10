"""Independent API and own-command semantic checks for all accepted hidden-world tactical variants."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from fusion_constructed import game
from hidden_line_robustness import private_diagnostic
from runtime import Matches,core_root,load_engine,sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


def verify(core,ds,row,expected=None):
    g=game(core,ds,row["seed"]);batch=Matches(0,1,1,pairs=[(0,1)],seeds=[row["seed"]],deck_definitions=ds,observation_version=8)
    actor=row["actor"];record=[];n=0;boundaries=0
    for i,a in enumerate([*row["prefix"],None]):
        assert g.decision_player==batch.seat[0] and g.mask()==batch.mask[0].tobytes() and g.observation_v8()==batch.obs[0].tobytes()
        info=g.player_information(actor)
        semantic=core.describe_action(g,a) if g.decision_player==actor and a is not None else None
        item=(g.decision_player==actor,hashlib.sha256(info.encode()).digest(),g.mask() if g.decision_player==actor else None,semantic)
        if expected is None:record.append(item)
        else:assert item==expected[i],(row["seed"],i,a)
        boundaries+=1;n+=semantic is not None
        if a is not None:
            assert g.mask()[a];r,d,c=g.step(a);batch.step(np.array([a],np.int64))
            assert r==batch.reward[0] and bool(d or c)==bool(batch.done[0])
    deck=json.loads(g.fingerprint())["state"]["players"][actor]["deck"]
    physical=[c if isinstance(c,int) else c["definition"] for c in reversed(deck[-2:])]
    return g,record,boundaries,n,physical


def run():
    core=load_engine();fixtures=json.loads((core_root()/"data/decks/fixtures.json").read_bytes());all_counts={};exceptions=[]
    for behavior in ("board","uniform"):
        bank=json.loads((RAW/f"mixed-lethal-bank-{behavior}.json").read_bytes())["cases"]
        for kind in ("opp_hand","own_draw"):
            data=json.loads((RAW/f"hidden-lethals-{behavior}-{kind}.json").read_bytes());assert data["complete"]
            c=Counter()
            for res in data["cases"]:
                if not res["variants"]:continue
                r=bank[res["index"]];actor=r["actor"];ds=[fixtures[r["own"]],fixtures[r["opponent"]]]
                _,reference,_,_,_=verify(core,ds,r);c["roots"]+=1
                for v in res["variants"]:
                    seat=v["changed_seat"];ids=ds[seat]["card_ids"].copy();i,j=v["swap"];ids[i],ids[j]=ids[j],ids[i]
                    altered=ds.copy();altered[seat]=dict(ds[seat],card_ids=ids)
                    g,_,boundaries,commands,physical=verify(core,altered,r,reference)
                    assert list(private_diagnostic(g,actor,kind))==v["diagnostic"]
                    c["variants"]+=1;c["paired_prefix_boundaries"]+=boundaries;c["matched_own_command_descriptions"]+=commands
                    if kind=="own_draw":
                        if physical[0]==v["diagnostic"][0]:c["first_pass_draw_was_physical_top"]+=1
                        elif len(exceptions)<8:exceptions.append(dict(seed=r["seed"],physical=physical,probe=v["diagnostic"]))
            all_counts[f"{behavior}-{kind}"]=dict(c);print(behavior,kind,c,flush=True)
    atomic_json(RAW/"hidden-lethals-qualification.json",dict(binding=sha(core.__file__),runs=all_counts,pass_probe_exceptions=exceptions,
        scope="Both adapters replayed every original and alternate command. For the fixed viewer at each decision checked their entire native audit, their own legal mask if acting, and the full description of every private action they actually took. Oracle physical deck order is read only after qualification to distinguish the top card from draws produced by later events under the neutral pass probe."))


if __name__=="__main__":run()
