"""Fresh normal mixed-lethal banks and fully replayed sampled-checkpoint occupancy."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from natural_mixed_lethals import collect,find_line
from natural_tactics import normal
from runtime import core_root,load_engine,sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


def archived(name,out):
    src=RAW/f"recipe-small{name}-exposure.json";data=json.loads(src.read_bytes())
    root=core_root();core=load_engine();cards=json.loads((root/"data/decks/fixtures.json").read_bytes())
    stats=Counter();cases=[]
    for i,r in enumerate(data["games"]):
        seat0,seat1,seed=r["own"],r["opp"],r["seed"]
        g=normal(core,cards,seat0,seat1,seed);used=set();found=False
        for idx,a in enumerate(r["actions"]):
            assert not g.terminated and not g.truncated and g.mask()[a]
            actor=g.decision_player;mask=g.mask();v=g.observation_v6();legal=g.legal_actions();turn=v[0]
            nonattack=any(1<=act<10 or 40<=act<45 or act>=63 for act in legal)
            if not found and mask[0] and nonattack and v[5]<=10 and (actor,turn) not in used and len(used)<8:
                used.add((actor,turn));stats["candidate_main_decisions"]+=1
                attack,n,unclear=find_line(g,actor,4,500,True);stats["attack_nodes"]+=n
                if unclear:stats["attack_budget_unknown"]+=1
                elif attack:stats["attack_already_solves"]+=1
                else:
                    line,n,unclear=find_line(g,actor,4,420,False);stats["mixed_nodes"]+=n
                    if unclear:stats["mixed_budget_unknown"]+=1
                    elif line:
                        found=True
                        cases.append(dict(seed=seed,trial=i//49,own=seat0,opponent=seat1,actor=actor,
                                          witness=list(line),prefix=r["actions"][:idx],view_sha=hashlib.sha256(v).hexdigest(),
                                          mask_sha=hashlib.sha256(mask).hexdigest()))
            _,done,cut=g.step(a)
        expected=.5 if cut or g.winner is None else float(g.winner==0)
        assert (done or cut) and bool(cut)==r["truncated"] and expected==r["score"],(seed,g.winner,done,cut)
        stats["games"]+=1;stats["commands"]+=len(r["actions"])
        if (i+1)%98==0:print(name,i+1,len(cases),flush=True)
    assert len(data["games"])==392
    atomic_json(out,dict(behavior=name,source=src.name,source_hash=sha(src),source_binding=data["binding"],binding=sha(core.__file__),
                         stats=dict(stats),cases=cases,scope="Complete archived stochastic self-play paths are replayed including results. The first qualifying mixed lethal only is retained, then replay continues to verify the terminal score. This is an offline state-selection audit."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("behavior",choices=("uniform","board","4m","10m"));b=p.parse_args().behavior
    dest=RAW/f"confirmation-bank-{b}.json"
    if b in ("uniform","board"):collect(dest,b,16,44)
    else:archived(b,dest)
