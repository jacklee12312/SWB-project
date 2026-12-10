"""Replay archived ordinary decisions to count how often the proposed fusion features are positive."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
from artifact_stages import ALPHA,STRIKER,FORTIFIER,OMEGA
from barrier_exposure import digest
from natural_tactics import normal
from runtime import Matches,core_root,load_engine,sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


class Run:
    def __init__(self,kind,ids):
        self.kind=kind;self.ids=ids;self.count=Counter();self.games=defaultdict(set);self.obs_hash=hashlib.sha256()
    def add(self,row,move,game):
        self.count["commands"]+=1;self.obs_hash.update(row[:2988].tobytes())
        hand=row[32:104].reshape(9,8);cards=self.ids[hand[:,0].astype(int)+256*hand[:,1].astype(int)]
        receipts=row[2988:].view("<u2").reshape(9,4)
        candidates=row[1808:2704].reshape(112,8);active=candidates[:,0]==12
        for tag,truth in (
            ("striker_or_fortifier_held",np.isin(cards,(STRIKER,FORTIFIER)).any()),
            ("alpha_held",(cards==ALPHA).any()),("omega_held",(cards==OMEGA).any()),
            ("fusion_opportunity",active.any()),("fusion_opened",active[move]),
            ("any_own_current_form_material",(receipts[:,0]>0).any()),
            ("any_named_membership",(receipts[:,3]>0).any()),
            ("alpha_with_progress",((cards==ALPHA)&(receipts[:,0]>0)).any())):
            if truth:self.count[tag]+=1;self.games[tag].add(game)
    def result(self,games,path):return dict(behavior=self.kind,games=games,counts=dict(self.count),affected_games={k:len(v) for k,v in self.games.items()},raw=path.name,source_sha=sha(path),v6_trace_sha=self.obs_hash.hexdigest())


def run():
    engine=load_engine();root=core_root();decks=json.loads((root/"data/decks/fixtures.json").read_bytes())
    ids=np.array([0]+[c["card_id"] for c in json.loads((root/"data/bundle.json").read_bytes())["cards"]])
    rows={}
    for kind in ("uniform","board"):
        rec=Run(kind,ids);path=RAW/f"barrier-rules64-{kind}.npz"
        with np.load(path) as z:cases,steps=z["cases"],z["steps"]
        k=0
        for i,r in enumerate(cases):
            g=normal(engine,decks,int(r["own"]),int(r["opp"]),int(r["seed"]))
            for t in range(int(r["length"])):
                s=steps[k];k+=1;actor=g.decision_player
                assert i==s["case"] and t==s["index"] and actor==s["actor"] and digest(g.mask())==s["mask"]
                raw=g.observation_v7();assert raw[:2988]==g.observation_v6()
                move=int(s["action"]);rec.add(np.frombuffer(raw,np.uint8),move,i)
                reward,end,cut=g.step(move)
                if t+1==r["length"]:
                    score=.5 if reward==0 else float((reward>0)==(actor==0))
                    assert (end or cut) and score==r["score"] and cut==r["cut"]
                else:assert not (end or cut)
        assert k==len(steps);rows[kind]=rec.result(len(cases),path);print(kind,rows[kind]["counts"],flush=True)
    for name in ("small4m","small10m"):
        fresh=RAW/("recipe-"+name+"-exposure.json")
        if fresh.is_file():
            sample=json.loads(fresh.read_bytes())
            assert sample["binding"]==sha(engine.__file__)
            rows[name]=sample["summary"]
    atomic_json(RAW/"recipe-observability.json",dict(binding=sha(engine.__file__),runs=rows,
        sample_games=sum(r["games"] for r in rows.values()),sample_commands=sum(r["counts"]["commands"] for r in rows.values()),
        scope="Counts are per acting-seat decision, including menus, plus affected normal game counts. Board and uniform reproduce archived masks, seats, actions and outcomes. Frozen model exposures are sampled anew on the accepted rules; old sampled commands can diverge. No inference from absent observations to global unreachability."))


if __name__=="__main__":run()
